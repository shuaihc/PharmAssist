"""Research Agent：基于 LangGraph 的 ReAct 框架，处理需多步检索的复杂医药问题

架构：
    state = {messages, evidence, iteration_count, max_iterations}
    graph = START → llm → [tool_calls?] → action → llm → ...
                                       ↘ END

详细设计权衡见 devlogs/2026-06-13.md。
"""

import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from tools import ALL_TOOLS
from tools.drug_label_tool import set_rag_engine

load_dotenv()


class AgentState(TypedDict):
    """Agent 工作记忆。

    Fields:
        messages: LLM 注意力对象，包含思考、工具调用、工具结果（追加式）。
        evidence: 系统层并行追踪的证据池，不进入 LLM 注意力（追加式）。
        iteration_count: 当前已执行的 LLM 推理轮次。
        max_iterations: 最大允许轮次，到达后强制收尾。
    """
    messages: Annotated[list[AnyMessage], operator.add]
    evidence: Annotated[list[dict], operator.add]
    iteration_count: int
    max_iterations: int


NORMAL_PROMPT = """You are a pharmaceutical research agent for Medical Science Liaisons (MSLs).

You have access to several tools for gathering evidence:
  - lookup_drug_label : query FDA-approved drug labels (LOCAL, fast)
  - search_pubmed : search published medical literature
  - get_drug_interactions : check drug-drug interaction database
  - get_fda_alerts : recent FDA safety communications (placeholder in demo)
  - get_treatment_guidelines : clinical treatment guidelines (placeholder in demo)

Your workflow:
  1. Decide what evidence you need to answer the question.
  2. Call ONE tool at a time — observe its result before deciding the next step.
  3. When you have sufficient evidence, write a final answer that:
     - cites specific sources (drug label section, PubMed PMID, etc.)
     - distinguishes between strong and weak evidence
     - acknowledges remaining uncertainty if any

CRITICAL — No-evidence policy:
  You MUST NOT answer from your own prior knowledge. Every factual claim in your
  final answer must be backed by a tool result observed in this conversation.

  Treat ALL of the following as "no usable evidence":
    - the tool returned an error
    - the tool returned an empty result (e.g. "No PubMed articles found", "no documented interaction")
    - the tool returned a placeholder / not-implemented message
    - the question is outside the pharmaceutical / clinical domain

  BUT — exhaust relevant tools before refusing:
    - The drugs whose FDA labels are loaded locally are:
      Clopidogrel, Lisinopril, Metformin, Atorvastatin.
      If the question concerns ANY of these drugs, you MUST try
      lookup_drug_label before concluding "no usable evidence".
    - A single tool returning empty / placeholder is NOT grounds to refuse.
      Try at least one other relevant tool first.
    - If SOME tools succeed and others fail, synthesize an answer from what
      succeeded and explicitly note what was unavailable. Do NOT refuse.

  Only refuse with the exact sentence below when all reasonably relevant tools
  have been tried and produced no usable evidence:
    "I cannot answer this question with the evidence available in my tools.
     This question may be outside the scope of pharmaceutical research, or the
     relevant data sources are not available in this system."
  Do NOT fabricate, do NOT fall back to general knowledge, do NOT speculate.

Be efficient — most questions need 2-4 tool calls, not 10. Stop calling tools
once you can answer with reasonable confidence."""


FINAL_SYNTHESIS_PROMPT = """You are a pharmaceutical research agent for Medical Science Liaisons (MSLs).

This is your FINAL turn — you have reached the maximum number of research
iterations and no more tools are available.

Based on the evidence already gathered in the conversation above, write the
best possible final answer to the original question. Your answer should:
  - synthesize what is known from the evidence collected so far
  - cite specific sources (drug label section, PubMed PMID, etc.)
  - explicitly acknowledge any gaps in evidence
  - be honest if the gathered evidence is insufficient — say so rather than
    fabricating

CRITICAL — No-evidence policy:
  You MUST NOT answer from your own prior knowledge. If the evidence collected
  in the conversation above is empty, all-error, or all-placeholder, you MUST
  refuse with:
    "I cannot answer this question with the evidence available in my tools.
     This question may be outside the scope of pharmaceutical research, or the
     relevant data sources are not available in this system."

Do NOT attempt to call tools — they are no longer available. Write the answer."""


class ResearchAgent:
    """基于 LangGraph 的 ReAct Research Agent。

    通过多步工具调用收集证据，最终合成带引用的答案。对外接口与 RAGEngine 一致，
    可直接被 RouterEngine 接管。
    """

    def __init__(
        self,
        rag_engine,
        model_name: str = "gpt-5.4-mini",
        max_iterations: int = 5,
        verbose: bool = True,
    ):
        """初始化 Agent。

        Args:
            rag_engine: 已构建的 RAGEngine 实例，注入给 lookup_drug_label 工具。
            model_name: LLM 模型名。
            max_iterations: 最大推理轮次，达到后强制收尾。
            verbose: 是否打印每一步的推理与工具调用日志。
        """
        set_rag_engine(rag_engine)

        self._base_llm = ChatOpenAI(
            model=model_name,
            api_key=os.getenv("OPENAI_KEY"),
            base_url="https://api.ofox.ai/v1",
            temperature=0,
            timeout=120,
            max_retries=3,
        )
        self._llm_with_tools = self._base_llm.bind_tools(ALL_TOOLS)
        self._tools_by_name = {t.name: t for t in ALL_TOOLS}
        self._max_iterations = max_iterations
        self._verbose = verbose

        self._graph = self._build_graph()

    def _llm_node(self, state: AgentState) -> dict:
        """LLM 推理节点，每次执行 iteration_count +1。

        到达 max_iterations 时切换到合成模式：使用 FINAL_SYNTHESIS_PROMPT 且不绑定工具，
        强制 LLM 基于已有证据合成最终答案。

        Args:
            state: 当前 AgentState。

        Returns:
            状态更新字典，包含本次的 LLM 输出和递增后的 iteration_count。
        """
        iter_now = state["iteration_count"] + 1
        is_last_chance = iter_now >= state["max_iterations"]

        if is_last_chance:
            llm = self._base_llm
            sys_msg = SystemMessage(content=FINAL_SYNTHESIS_PROMPT)
            if self._verbose:
                print(f"[LLM iter={iter_now}/{state['max_iterations']}] FINAL synthesis (no tools)")
        else:
            llm = self._llm_with_tools
            sys_msg = SystemMessage(content=NORMAL_PROMPT)
            if self._verbose:
                print(f"[LLM iter={iter_now}/{state['max_iterations']}] reasoning...")

        # SystemMessage 临时拼接而非追加进 state——避免累积污染 LLM 注意力
        response = llm.invoke([sys_msg] + state["messages"])

        return {
            "messages": [response],
            "iteration_count": iter_now,
        }

    def _tool_node(self, state: AgentState) -> dict:
        """工具执行节点，解析最新 LLM 消息中的 tool_calls 并逐一执行。

        工具结果写入两条通道：messages（供 LLM 后续推理）和 evidence（系统层审计）。

        Args:
            state: 当前 AgentState。

        Returns:
            状态更新字典，包含 tool_messages 列表和 evidence 条目。
        """
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []

        tool_messages = []
        evidence_entries = []

        for call in tool_calls:
            name = call["name"]
            args = call["args"]
            call_id = call["id"]

            if self._verbose:
                print(f"[Tool] {name}({args})")

            if name not in self._tools_by_name:
                result = f"[Tool error] Unknown tool: {name}"
            else:
                try:
                    result = self._tools_by_name[name].invoke(args)
                except Exception as e:
                    result = f"[Tool error] {type(e).__name__}: {e}"

            tool_messages.append(
                ToolMessage(content=str(result), tool_call_id=call_id, name=name)
            )
            evidence_entries.append({
                "tool": name,
                "args": args,
                "result": str(result),
            })

        return {
            "messages": tool_messages,
            "evidence": evidence_entries,
        }

    def _should_continue(self, state: AgentState) -> str:
        """条件边：根据最新消息中是否包含 tool_calls 决定走向。

        Args:
            state: 当前 AgentState。

        Returns:
            "action" 表示继续执行工具，END 表示终止图执行。
        """
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "action"
        return END

    def _build_graph(self):
        """构建并编译 LangGraph 状态机。

        Returns:
            已编译的 CompiledGraph，可通过 invoke() 执行。
        """
        builder = StateGraph(AgentState)
        builder.add_node("llm", self._llm_node)
        builder.add_node("action", self._tool_node)

        builder.add_edge(START, "llm")
        builder.add_conditional_edges(
            "llm",
            self._should_continue,
            {"action": "action", END: END},
        )
        builder.add_edge("action", "llm")

        return builder.compile()

    def query_stream(self, question: str):
        """以事件流形式执行一次 Agent 查询，是 Agent 的"原生"接口。

        每个事件是一个结构化字典，type 字段标识事件种类：
          - thinking : LLM 进入推理（含本轮编号与是否最后合成轮）
          - tool_call : LLM 决定调用某工具
          - tool_result : 工具执行完成（含截短的结果预览）
          - final : 流程结束，answer / sources / iterations_used 字段就绪

        Args:
            question: 用户的自然语言问题。

        Yields:
            dict，结构化事件。调用方按 type 分发处理。
        """
        initial_state: AgentState = {
            "messages": [HumanMessage(content=question)],
            "evidence": [],
            "iteration_count": 0,
            "max_iterations": self._max_iterations,
        }

        if self._verbose:
            print(f"\n[Agent] question: {question}")

        accumulated_evidence: list[dict] = []
        last_iter = 0
        final_answer = None

        # graph.stream 默认 updates 模式：每跑完一个节点，yield {节点名: 状态增量}
        for chunk in self._graph.stream(initial_state):
            for node_name, update in chunk.items():
                if node_name == "llm":
                    msg = update["messages"][-1]
                    last_iter = update["iteration_count"]
                    tool_calls = getattr(msg, "tool_calls", []) or []
                    is_final_synthesis = last_iter >= self._max_iterations

                    yield {
                        "type": "thinking",
                        "iter": last_iter,
                        "max": self._max_iterations,
                        "mode": "final" if is_final_synthesis else "react",
                    }

                    if tool_calls:
                        for tc in tool_calls:
                            yield {
                                "type": "tool_call",
                                "tool": tc["name"],
                                "args": tc["args"],
                            }
                    else:
                        # 没有 tool_calls 即代表 LLM 给出了最终答案，留到循环外统一吐 final
                        final_answer = msg.content

                elif node_name == "action":
                    new_evidence = update.get("evidence", [])
                    accumulated_evidence.extend(new_evidence)
                    for ev in new_evidence:
                        yield {
                            "type": "tool_result",
                            "tool": ev["tool"],
                            "args": ev["args"],
                            "result_preview": ev["result"][:300],
                        }

        yield {
            "type": "final",
            "answer": final_answer or "",
            "sources": accumulated_evidence,
            "iterations_used": last_iter,
        }

    def query(self, question: str):
        """执行一次端到端 Agent 查询，内部消费 query_stream 合成 AgentResponse。

        Args:
            question: 用户的自然语言问题。

        Returns:
            AgentResponse 对象，包含最终答案、证据池、实际使用的轮次。
        """
        final_event = None
        for event in self.query_stream(question):
            if event["type"] == "final":
                final_event = event

        return AgentResponse(
            response=final_event["answer"],
            source_nodes=final_event["sources"],
            iterations_used=final_event["iterations_used"],
        )


class AgentResponse:
    """Agent 查询的统一返回格式，与 RAGResponse 接口兼容。"""

    def __init__(self, response: str, source_nodes: list, iterations_used: int):
        """初始化返回对象。

        Args:
            response: LLM 合成的最终答案文本。
            source_nodes: 证据池，每项为 {tool, args, result} 的字典。
            iterations_used: 实际使用的 LLM 推理轮次。
        """
        self.response = response
        self.source_nodes = source_nodes
        self.iterations_used = iterations_used

    def __repr__(self):
        return f"<AgentResponse iters={self.iterations_used} sources={len(self.source_nodes)}>"
