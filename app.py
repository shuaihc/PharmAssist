"""PharmAssist Gradio 前端：双栏布局 + 流式事件驱动 UI。"""

import os
import sys

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engines.rag_engine import get_query_engine
from engines.research_agent import ResearchAgent
from routers.query_router import RouterEngine


print("Loading RAG engine...")
RAG = get_query_engine("data/drug_labels", "storage")

print("Initializing Research Agent...")
AGENT = ResearchAgent(rag_engine=RAG, max_iterations=5, verbose=False)

print("Initializing Router Engine...")
ROUTER = RouterEngine(rag_engine=RAG, agent_engine=AGENT)


EXAMPLE_QUESTIONS = [
    "What are the contraindications of clopidogrel?",
    "What is metformin's mechanism of action?",
    "Compare the bleeding risk between Clopidogrel and other P2Y12 inhibitors based on recent clinical trials.",
    "What are the alternative treatments for Clopidogrel in CYP2C19 poor metabolizers, and what is the supporting evidence?",
    "What are the recent FDA safety updates for Lisinopril regarding angioedema risk in different populations?",
]


def _format_router_event(event: dict) -> str:
    """将 router 事件渲染为 trace 面板的一行 Markdown。"""
    decision = event["decision"]
    score = event["score"]
    icon = "🟢" if decision == "rag" else "🟡"
    return f"{icon} **[Router]** decision = `{decision}`  ·  score = `{score:.3f}`  ·  {event['reason']}"


def _format_rag_done_event(event: dict) -> str:
    """将 rag_done 事件渲染为 trace 面板的一行。"""
    if event["insufficient"]:
        return "🟠 **[RAG]** answered, but flagged as insufficient — soft fallback will trigger"
    return f"🟢 **[RAG]** answered  ·  {len(event['sources'])} source(s)"


def _format_fallback_event(event: dict) -> str:
    """将 fallback 事件渲染为 trace 面板的一行。"""
    return "🔁 **[Fallback]** escalating from RAG to Research Agent"


def _format_thinking_event(event: dict) -> str:
    """将 thinking 事件渲染为 trace 面板的一行。"""
    mode_label = "FINAL synthesis (no tools)" if event["mode"] == "final" else "ReAct reasoning"
    return f"🤔 **[Agent iter {event['iter']}/{event['max']}]** {mode_label}"


def _format_tool_call_event(event: dict) -> str:
    """将 tool_call 事件渲染为 trace 面板的一行。"""
    args_repr = ", ".join(f"{k}={v!r}" for k, v in event["args"].items())
    return f"🔧 **[Tool call]** `{event['tool']}({args_repr})`"


def _format_tool_result_event(event: dict) -> str:
    """将 tool_result 事件渲染为 trace 面板的一行。"""
    preview = event["result_preview"].replace("\n", " ")
    if len(preview) > 200:
        preview = preview[:200] + "…"
    return f"📥 **[Tool result]** `{event['tool']}` → {preview}"


def _format_final_event(event: dict) -> str:
    """将 final 事件渲染为 trace 面板的一行。"""
    return f"✅ **[Final]** route = `{event['route']}`"


_EVENT_FORMATTERS = {
    "router": _format_router_event,
    "rag_done": _format_rag_done_event,
    "fallback": _format_fallback_event,
    "thinking": _format_thinking_event,
    "tool_call": _format_tool_call_event,
    "tool_result": _format_tool_result_event,
    "final": _format_final_event,
}


def _format_sources(sources: list) -> str:
    """将 final 事件的 sources 渲染为 Markdown 列表。

    RAG 路径下 sources 为 metadata 字典；Agent 路径下为 evidence 字典。
    """
    if not sources:
        return "_(no sources)_"

    lines = []
    for i, s in enumerate(sources, 1):
        if "tool" in s:
            args_repr = ", ".join(f"{k}={v!r}" for k, v in s.get("args", {}).items())
            lines.append(f"{i}. **{s['tool']}**(`{args_repr}`)")
        else:
            drug = s.get("drug", "?")
            section = s.get("section_name", "?")
            lines.append(f"{i}. **{drug}** / {section}")
    return "\n".join(lines)


def on_submit(question: str):
    """Gradio 提交 handler：消费 RouterEngine.query_stream 增量更新 UI。

    Args:
        question: 输入框中的用户问题。

    Yields:
        (answer_md, trace_md, sources_md) 三元组，对应三个输出组件。
    """
    if not question or not question.strip():
        yield "_请输入一个问题_", "", ""
        return

    trace_lines = []
    answer_md = "_⏳ Thinking..._"
    sources_md = ""

    yield answer_md, "", sources_md

    for event in ROUTER.query_stream(question.strip()):
        formatter = _EVENT_FORMATTERS.get(event["type"])
        if formatter is not None:
            trace_lines.append(formatter(event))

        if event["type"] == "final":
            answer_md = event["answer"]
            sources_md = _format_sources(event["sources"])

        yield answer_md, "\n\n".join(trace_lines), sources_md


def build_app() -> gr.Blocks:
    """构建并返回 Gradio Blocks 应用。"""
    with gr.Blocks(title="PharmAssist", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 💊 PharmAssist\n"
            "面向 MSL 的医药知识助手 · Query Router → RAG / Research Agent 双引擎架构"
        )

        with gr.Row():
            with gr.Column(scale=2):
                question_box = gr.Textbox(
                    label="提问",
                    placeholder="例如：What are the contraindications of clopidogrel?",
                    lines=3,
                )
                submit_btn = gr.Button("提交", variant="primary")

                gr.Markdown("### 答案")
                answer_box = gr.Markdown(value="_等待提问..._")

                gr.Markdown("### 引用 / 证据")
                sources_box = gr.Markdown(value="")

            with gr.Column(scale=1):
                gr.Markdown("### 路由轨迹")
                trace_box = gr.Markdown(
                    value="_提交问题后，这里会实时显示路由决策、Agent 推理与工具调用_"
                )

        gr.Examples(
            examples=EXAMPLE_QUESTIONS,
            inputs=question_box,
            label="示例问题（前 2 个走 RAG，后 3 个会被升格到 Agent）",
        )

        submit_btn.click(
            fn=on_submit,
            inputs=question_box,
            outputs=[answer_box, trace_box, sources_box],
        )
        question_box.submit(
            fn=on_submit,
            inputs=question_box,
            outputs=[answer_box, trace_box, sources_box],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
