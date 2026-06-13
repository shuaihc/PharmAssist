"""Research Agent 端到端验证脚本：跑硬误判复杂问题，检查 ReAct 循环与证据采集。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.rag_engine import get_query_engine
from engines.research_agent import ResearchAgent
from routers.query_router import RouterEngine


# 在 Phase 2 软兜底阶段被升格至 Agent 的复杂问题，作为 Phase 3 回归测试集
HARD_CASES = [
    ("C3", "Compare the bleeding risk between Clopidogrel and other P2Y12 inhibitors based on recent clinical trials."),
    ("C4", "What are the alternative treatments for Clopidogrel in CYP2C19 poor metabolizers, and what is the supporting evidence?"),
    ("C8", "What are the recent FDA safety updates for Lisinopril regarding angioedema risk in different populations?"),
]


def main():
    """构建 RAG + Agent + Router 三层引擎，在硬误判问题上验证完整链路。"""
    print("Loading RAG engine...")
    rag = get_query_engine("data/drug_labels", "storage")

    print("Initializing Research Agent...")
    agent = ResearchAgent(rag_engine=rag, max_iterations=5, verbose=True)

    router_engine = RouterEngine(rag_engine=rag, agent_engine=agent)

    print("\n" + "=" * 80)
    print("PHASE 3 END-TO-END VERIFICATION")
    print("=" * 80)

    for qid, question in HARD_CASES:
        print("\n" + "-" * 80)
        print(f"  [{qid}] {question}")
        print("-" * 80)

        resp = router_engine.query(question)

        print(f"\n  Final route: {resp.route}")
        print(f"  Trace:")
        for line in resp.trace:
            print(f"    {line}")

        print(f"\n  Final answer:")
        print(f"    {resp.answer[:1000]}")
        if len(resp.answer) > 1000:
            print(f"    ... [truncated, full length: {len(resp.answer)} chars]")

        if resp.sources:
            print(f"\n  Evidence collected ({len(resp.sources)} entries):")
            for i, ev in enumerate(resp.sources, 1):
                if isinstance(ev, dict) and "tool" in ev:
                    args_short = str(ev.get("args", ""))[:80]
                    print(f"    [{i}] {ev['tool']}({args_short})")
                else:
                    print(f"    [{i}] {ev}")


if __name__ == "__main__":
    main()
