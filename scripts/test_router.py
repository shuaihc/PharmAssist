"""Router 端到端测试脚本：在测试集上验证路由准确率。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.rag_engine import get_query_engine
from routers.query_router import QueryRouter


def main():
    """加载测试集，逐题调用 QueryRouter 并打印路由结果与整体准确率。"""
    test_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "tests", "router_test_questions.json")
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    print("Loading RAG engine...")
    rag = get_query_engine("data/drug_labels", "storage")
    router = QueryRouter(rag)

    correct = 0
    total = 0
    failures = []

    print("\n" + "=" * 80)
    print("ROUTING TEST")
    print("=" * 80)

    for q in test_data["simple_questions"]:
        decision, score, reason = router.route(q["question"])
        ok = decision == "rag"
        correct += ok
        total += 1
        mark = "✓" if ok else "✗"
        print(f"  {mark} [{q['id']}] expected=rag  got={decision:5}  score={score:.3f}  | {q['question'][:55]}")
        if not ok:
            failures.append((q["id"], "rag", decision, q["question"]))

    print()
    for q in test_data["complex_questions"]:
        decision, score, reason = router.route(q["question"])
        ok = decision == "agent"
        correct += ok
        total += 1
        mark = "✓" if ok else "✗"
        print(f"  {mark} [{q['id']}] expected=agent got={decision:5}  score={score:.3f}  | {q['question'][:55]}")
        if not ok:
            failures.append((q["id"], "agent", decision, q["question"]))

    print("\n" + "=" * 80)
    print(f"  Accuracy: {correct}/{total} = {correct/total:.1%}")
    if failures:
        print(f"\n  Misrouted ({len(failures)}):")
        for fid, expected, got, qtext in failures:
            print(f"    [{fid}] expected {expected}, got {got}: {qtext[:70]}")
    print("=" * 80)


if __name__ == "__main__":
    main()
