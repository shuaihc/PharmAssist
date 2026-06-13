"""Query Router：按查询复杂度路由到 RAG 或 Research Agent

策略：硬阈值 + 软兜底
    Step 1: 检索打分。top_k_avg >= THRESHOLD → 走 RAG；否则 → Agent
    Step 2: 走 RAG 但答案出现"信息不足"语义 → 升格到 Agent
"""

# 检索分数阈值（由 scripts/calibrate_router.py 校准得出）
ROUTE_THRESHOLD = 0.79

# 软兜底关键词：RAG 答案中出现以下任一关键词即触发升格。
# 与 engines/rag_engine.py 的 system prompt 形成上下游契约——
# RAG 在超纲或信息不足时主动输出包含这些关键词的固定句式。
INSUFFICIENT_MARKERS = [
    # 主动认怂类
    "don't know",
    "do not know",
    "i don't know",
    # 超纲专用回复（与 rag system prompt 约定的固定句式）
    "beyond the drug label",
    "requires information beyond",
    # 委婉认怂类
    "context does not provide",
    "does not provide",
    "context does not contain",
    "does not contain",
    "no supporting evidence",
    # 通用否认类
    "does not cover",
    "not covered",
    "insufficient",
    "not provided",
    "label does not",
    "not specified",
    "no information",
    "not mentioned",
]


class QueryRouter:
    """无状态的路由判断器。"""

    def __init__(self, rag_engine, threshold: float = ROUTE_THRESHOLD):
        """初始化路由器。

        Args:
            rag_engine: 已构建的 RAGEngine 实例，仅用于检索打分。
            threshold: 路由阈值，top_k_avg 大于等于此值走 RAG。
        """
        self._rag = rag_engine
        self._threshold = threshold

    def route(self, query: str):
        """根据 top_k 平均分决定路由方向。

        Args:
            query: 用户的自然语言问题。

        Returns:
            (decision, score, reason) 三元组：
                decision: "rag" 或 "agent"
                score: top_k 检索分平均值
                reason: 人类可读的路由原因
        """
        nodes = self._rag.retrieve_with_scores(query)
        scores = [n.score for n in nodes if n.score is not None]
        if not scores:
            return ("agent", 0.0, "no retrieval results")

        avg = sum(scores) / len(scores)

        if avg >= self._threshold:
            return ("rag", avg, f"top_k_avg={avg:.3f} >= {self._threshold}")
        else:
            return ("agent", avg, f"top_k_avg={avg:.3f} < {self._threshold}")

    @staticmethod
    def is_answer_insufficient(answer: str) -> bool:
        """检测 RAG 答案是否表达了"信息不足"语义。

        Args:
            answer: RAG 引擎返回的答案文本。

        Returns:
            True 表示答案命中 INSUFFICIENT_MARKERS 任一关键词。
        """
        if not answer:
            return True
        lowered = answer.lower()
        return any(marker in lowered for marker in INSUFFICIENT_MARKERS)


class RouterEngine:
    """统一查询入口：路由 → 执行对应引擎 → 必要时软兜底升格。"""

    def __init__(self, rag_engine, agent_engine=None):
        """初始化路由引擎。

        Args:
            rag_engine: 已构建的 RAGEngine 实例。
            agent_engine: 已构建的 ResearchAgent 实例，未提供时走占位回复。
        """
        self._rag = rag_engine
        self._agent = agent_engine
        self._router = QueryRouter(rag_engine)

    def query_stream(self, question: str):
        """以事件流形式执行端到端查询，是 RouterEngine 的"原生"接口。

        事件类型：
          - router : 路由决策（decision / score / reason）
          - rag_done : RAG 已产出答案（包含 answer / sources / insufficient 标志）
          - fallback : 触发软兜底，即将转交 Agent
          - thinking / tool_call / tool_result : 透传自 Agent.query_stream
          - final : 最终答案与引用就绪（route / score / answer / sources）

        Args:
            question: 用户的自然语言问题。

        Yields:
            dict，结构化事件。
        """
        decision, score, reason = self._router.route(question)
        yield {
            "type": "router",
            "decision": decision,
            "score": score,
            "reason": reason,
        }

        if decision == "rag":
            rag_resp = self._rag.query(question)
            insufficient = QueryRouter.is_answer_insufficient(rag_resp.response)

            yield {
                "type": "rag_done",
                "answer": rag_resp.response,
                "sources": rag_resp.source_nodes,
                "insufficient": insufficient,
            }

            if not insufficient:
                yield {
                    "type": "final",
                    "route": "rag",
                    "score": score,
                    "answer": rag_resp.response,
                    "sources": rag_resp.source_nodes,
                }
                return

            yield {"type": "fallback", "from": "rag", "to": "agent"}

            if self._agent is None:
                yield {
                    "type": "final",
                    "route": "rag(insufficient)",
                    "score": score,
                    "answer": rag_resp.response,
                    "sources": rag_resp.source_nodes,
                }
                return

            agent_final = None
            for event in self._agent.query_stream(question):
                if event["type"] == "final":
                    agent_final = event
                else:
                    yield event

            yield {
                "type": "final",
                "route": "rag→agent",
                "score": score,
                "answer": agent_final["answer"],
                "sources": agent_final["sources"],
            }
            return

        # decision == "agent"
        if self._agent is None:
            yield {
                "type": "final",
                "route": "agent(placeholder)",
                "score": score,
                "answer": "[Research Agent not implemented yet — this question requires multi-step reasoning beyond drug labels.]",
                "sources": [],
            }
            return

        agent_final = None
        for event in self._agent.query_stream(question):
            if event["type"] == "final":
                agent_final = event
            else:
                yield event

        yield {
            "type": "final",
            "route": "agent",
            "score": score,
            "answer": agent_final["answer"],
            "sources": agent_final["sources"],
        }

    def query(self, question: str):
        """执行端到端查询，内部消费 query_stream 合成 RouterResponse。

        Args:
            question: 用户的自然语言问题。

        Returns:
            RouterResponse 对象，包含答案、引用、路由轨迹与最终路由结果。
        """
        trace = []
        final_event = None

        for event in self.query_stream(question):
            trace.append(_event_to_trace_line(event))
            if event["type"] == "final":
                final_event = event

        return RouterResponse(
            answer=final_event["answer"],
            sources=final_event["sources"],
            route=final_event["route"],
            score=final_event.get("score", 0.0),
            trace=trace,
        )


def _event_to_trace_line(event: dict) -> str:
    """把结构化事件渲染为单行人类可读日志，用于 RouterResponse.trace 兼容旧测试。

    Args:
        event: query_stream 产出的事件字典。

    Returns:
        以 "[组件] 描述" 开头的单行字符串。
    """
    t = event["type"]
    if t == "router":
        return f"[Router] decision={event['decision']}  {event['reason']}"
    if t == "rag_done":
        return "[RAG] answered" + ("  (insufficient)" if event["insufficient"] else "")
    if t == "fallback":
        return "[Fallback] RAG signaled insufficient → escalate to Agent"
    if t == "thinking":
        return f"[Agent] iter {event['iter']}/{event['max']} mode={event['mode']}"
    if t == "tool_call":
        return f"[Agent] tool_call: {event['tool']}({event['args']})"
    if t == "tool_result":
        return f"[Agent] tool_result: {event['tool']}"
    if t == "final":
        return f"[Final] route={event['route']}"
    return f"[?] {event}"


class RouterResponse:
    """路由查询的统一返回格式。"""

    def __init__(self, answer: str, sources: list, route: str, score: float, trace: list):
        """初始化返回对象。

        Args:
            answer: 最终答案文本。
            sources: 引用来源（RAG 路径下为 metadata 列表，Agent 路径下为 evidence 列表）。
            route: 实际路由路径，例如 "rag" / "agent" / "rag→agent"。
            score: 检索打分。
            trace: 路由决策轨迹的文本日志。
        """
        self.answer = answer
        self.sources = sources
        self.route = route
        self.score = score
        self.trace = trace

    def __repr__(self):
        return f"<RouterResponse route={self.route} score={self.score:.3f}>"
