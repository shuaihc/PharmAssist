"""Router 阈值校准脚本：对 simple/complex 测试集分别打分，输出最优 top_k_avg 阈值。"""

import json
import os
import sys
import statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.rag_engine import get_query_engine


def compute_metrics(nodes):
    """从检索 nodes 中提取打分指标。

    Args:
        nodes: 检索器返回的 NodeWithScore 列表。

    Returns:
        dict，包含 max / avg / scores 三个字段。
    """
    scores = [n.score for n in nodes if n.score is not None]
    if not scores:
        return {"max": 0, "avg": 0, "scores": []}
    return {
        "max": max(scores),
        "avg": sum(scores) / len(scores),
        "scores": scores,
    }


def main():
    """读取测试集逐题打分，输出分布摘要并给出阈值建议。"""
    test_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "tests", "router_test_questions.json")
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    print("Loading RAG engine...")
    engine = get_query_engine("data/drug_labels", "storage")

    results = {"simple": [], "complex": []}

    print("\n" + "=" * 80)
    print("SIMPLE QUESTIONS")
    print("=" * 80)
    for q in test_data["simple_questions"]:
        nodes = engine.retrieve_with_scores(q["question"])
        metrics = compute_metrics(nodes)
        results["simple"].append({"id": q["id"], **metrics, "question": q["question"]})
        print(f"  [{q['id']}] max={metrics['max']:.3f}  avg={metrics['avg']:.3f}  | {q['question'][:60]}")

    print("\n" + "=" * 80)
    print("COMPLEX QUESTIONS")
    print("=" * 80)
    for q in test_data["complex_questions"]:
        nodes = engine.retrieve_with_scores(q["question"])
        metrics = compute_metrics(nodes)
        results["complex"].append({"id": q["id"], **metrics, "question": q["question"]})
        print(f"  [{q['id']}] max={metrics['max']:.3f}  avg={metrics['avg']:.3f}  | {q['question'][:60]}")

    simple_max = [r["max"] for r in results["simple"]]
    simple_avg = [r["avg"] for r in results["simple"]]
    complex_max = [r["max"] for r in results["complex"]]
    complex_avg = [r["avg"] for r in results["complex"]]

    print("\n" + "=" * 80)
    print("DISTRIBUTION SUMMARY")
    print("=" * 80)
    print(f"\n  SIMPLE  group (n={len(simple_avg)}):")
    print(f"    max  → mean={statistics.mean(simple_max):.3f}  median={statistics.median(simple_max):.3f}  range=[{min(simple_max):.3f}, {max(simple_max):.3f}]")
    print(f"    avg  → mean={statistics.mean(simple_avg):.3f}  median={statistics.median(simple_avg):.3f}  range=[{min(simple_avg):.3f}, {max(simple_avg):.3f}]")

    print(f"\n  COMPLEX group (n={len(complex_avg)}):")
    print(f"    max  → mean={statistics.mean(complex_max):.3f}  median={statistics.median(complex_max):.3f}  range=[{min(complex_max):.3f}, {max(complex_max):.3f}]")
    print(f"    avg  → mean={statistics.mean(complex_avg):.3f}  median={statistics.median(complex_avg):.3f}  range=[{min(complex_avg):.3f}, {max(complex_avg):.3f}]")

    print("\n" + "=" * 80)
    print("THRESHOLD RECOMMENDATION (based on top_k_avg)")
    print("=" * 80)
    simple_min_avg = min(simple_avg)
    complex_max_avg = max(complex_avg)

    if simple_min_avg > complex_max_avg:
        threshold = (simple_min_avg + complex_max_avg) / 2
        print(f"\n  Clean separation found.")
        print(f"  simple_min_avg = {simple_min_avg:.3f}")
        print(f"  complex_max_avg = {complex_max_avg:.3f}")
        print(f"  → Recommended threshold: {threshold:.3f}")
    else:
        all_points = [(s, "simple") for s in simple_avg] + [(c, "complex") for c in complex_avg]
        all_points.sort()
        best_threshold = 0
        best_acc = 0
        for i in range(len(all_points) - 1):
            t = (all_points[i][0] + all_points[i + 1][0]) / 2
            correct = sum(1 for s in simple_avg if s >= t) + sum(1 for c in complex_avg if c < t)
            acc = correct / len(all_points)
            if acc > best_acc:
                best_acc = acc
                best_threshold = t
        print(f"\n  Overlap detected — using best-split threshold.")
        print(f"  → Recommended threshold: {best_threshold:.3f}  (accuracy: {best_acc:.1%})")

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "tests", "router_calibration_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  Detailed results → {out_path}")


if __name__ == "__main__":
    main()
