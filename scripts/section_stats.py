"""药品 Label 文本长度统计脚本：辅助选择合理的 chunk/window 大小。"""

import json
import os
import glob
import statistics


def split_subsection_content(content, subsections):
    """按 subsection 标题将 section 文本拆分为子段落。

    Args:
        content: section 的完整文本。
        subsections: section 下的 subsection 标题列表。

    Returns:
        list，每个元素为 {name, content, char_count}；若拆分失败则返回整段。
    """
    if not subsections:
        return [{"name": "(full section)", "content": content, "char_count": len(content)}]

    parts = []
    remaining = content
    for i, sub_name in enumerate(subsections):
        idx = remaining.find(sub_name)
        if idx == -1:
            continue

        start = idx
        end = len(remaining)
        for next_sub in subsections[i + 1:]:
            next_idx = remaining.find(next_sub, start + len(sub_name))
            if next_idx != -1:
                end = next_idx
                break

        sub_content = remaining[start:end].strip()
        parts.append({
            "name": sub_name,
            "content": sub_content,
            "char_count": len(sub_content),
        })

    if not parts:
        return [{"name": "(full section)", "content": content, "char_count": len(content)}]

    return parts


def analyze_json(json_path):
    """统计单个药品 JSON 文件中各 subsection 的字符数。

    Args:
        json_path: 药品 Label JSON 文件路径。

    Returns:
        (drug_name, section_stats, all_subsection_lengths) 三元组。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    drug_name = data["drug_name"]
    all_subsection_lengths = []
    section_stats = []

    for section in data["sections"]:
        sec_name = section["name"]
        content = section["content"]
        subsections = section.get("subsections", [])

        sub_parts = split_subsection_content(content, subsections)

        for sp in sub_parts:
            all_subsection_lengths.append(sp["char_count"])
            section_stats.append({
                "drug": drug_name,
                "section": sec_name,
                "subsection": sp["name"],
                "char_count": sp["char_count"],
            })

    return drug_name, section_stats, all_subsection_lengths


def main():
    """遍历 data/drug_labels 下所有 JSON，输出单文件与全局长度分布统计。"""
    json_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "drug_labels")
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))

    all_lengths = []
    drug_summaries = []

    for jf in json_files:
        drug_name, stats, lengths = analyze_json(jf)
        all_lengths.extend(lengths)

        avg = statistics.mean(lengths) if lengths else 0
        median = statistics.median(lengths) if lengths else 0
        mn = min(lengths) if lengths else 0
        mx = max(lengths) if lengths else 0

        drug_summaries.append({
            "drug": drug_name,
            "count": len(lengths),
            "avg": avg,
            "median": median,
            "min": mn,
            "max": mx,
        })

        print(f"\n{'='*60}")
        print(f"  {drug_name} ({len(lengths)} subsections)")
        print(f"{'='*60}")
        for s in stats:
            print(f"  {s['section'][:40]:<42} | {s['subsection'][:30]:<32} | {s['char_count']:>6} chars")

        print(f"\n  Summary: avg={avg:.0f}, median={median:.0f}, min={mn}, max={mx}")

    print(f"\n{'='*60}")
    print(f"  GLOBAL STATS ({len(all_lengths)} subsections total)")
    print(f"{'='*60}")
    avg = statistics.mean(all_lengths)
    median = statistics.median(all_lengths)
    p25 = statistics.quantiles(all_lengths, n=4)[0]
    p75 = statistics.quantiles(all_lengths, n=4)[2]

    print(f"  Mean:   {avg:.0f} chars")
    print(f"  Median: {median:.0f} chars")
    print(f"  P25:    {p25:.0f} chars")
    print(f"  P75:    {p75:.0f} chars")
    print(f"  Min:    {min(all_lengths)} chars")
    print(f"  Max:    {max(all_lengths)} chars")

    # 估算每句 100 chars，用中位长度反推 window_size 量级
    est_sentence_chars = 100
    median_sentences = median / est_sentence_chars
    print(f"\n  --- Window Size Reference ---")
    print(f"  Median subsection: {median:.0f} chars ≈ {median_sentences:.1f} sentences (est. {est_sentence_chars} chars/sentence)")
    print(f"  Suggested window_size: 1-2 (for precise retrieval + minimal context)")
    print(f"  Or window_size: 3-5 (if answers need more surrounding context)")


if __name__ == "__main__":
    main()
