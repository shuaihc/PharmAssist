"""软兜底机制验证脚本：在硬阈值误判的复杂问题上检查 RAG → Agent 升格是否生效。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.rag_engine import get_query_engine
from routers.query_router import RouterEngine, QueryRouter


# 在校准阶段被硬阈值误判到 RAG 的复杂问题，用作软兜底回归测试
HARD_CASES = [
    ("C3", "Compare the bleeding risk between Clopidogrel and other P2Y12 inhibitors based on recent clinical trials."),
    ("C4", "What are the alternative treatments for Clopidogrel in CYP2C19 poor metabolizers, and what is the supporting evidence?"),
    ("C8", "What are the recent FDA safety updates for Lisinopril regarding angioedema risk in different populations?"),
]


def main():
    """对每个硬误判问题跑一次 RouterEngine.query，检查是否命中软兜底关键词。"""
    print("Loading RAG engine...")
    rag = get_query_engine("data/drug_labels", "storage")
    router_engine = RouterEngine(rag, agent_engine=None)

    print("\n" + "=" * 80)
    print("SOFT FALLBACK VERIFICATION")
    print("=" * 80)
    print("Goal: verify these 3 misrouted complex questions are caught by soft fallback")
    print()

    for qid, question in HARD_CASES:
        print("-" * 80)
        print(f"  [{qid}] {question}")
        print("-" * 80)

        resp = router_engine.query(question)

        print(f"  Final route: {resp.route}")
        print(f"  Trace:")
        for line in resp.trace:
            print(f"    {line}")
        print(f"\n  RAG answer (first 300 chars):")
        print(f"    {resp.answer[:300]}...")

        triggered = QueryRouter.is_answer_insufficient(resp.answer)
        marker = "✓ FALLBACK TRIGGERED" if triggered or "agent" in resp.route else "✗ NOT TRIGGERED"
        print(f"\n  {marker}")
        print()


if __name__ == "__main__":
    main()
