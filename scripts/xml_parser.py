"""SPL XML 解析脚本：将 FDA 药品说明书 XML 转换为结构化 JSON。"""

import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
import json
import sys
import os

ns = "{urn:hl7-org:v3}"


def extract_text(element):
    """从 XML 元素中提取纯文本，并清理嵌入的 HTML 标签。

    Args:
        element: XML 元素节点，可为 None。

    Returns:
        清洗后的纯文本字符串；元素为 None 时返回空字符串。
    """
    if element is None:
        return ""
    raw = ET.tostring(element, encoding="unicode")
    soup = BeautifulSoup(raw, "html.parser")
    return soup.get_text(separator="\n", strip=True)


def extract_metadata(root):
    """从 SPL XML 根节点提取药品元数据。

    Args:
        root: XML 根节点。

    Returns:
        dict，包含 set_id / drug_name / manufacturer / dosage_form / ndc / published_date 等字段。
    """
    metadata = {}

    # set_id: <setId root="xxx"/>
    set_id_elem = root.find(f".//{ns}setId")
    metadata["set_id"] = set_id_elem.get("root") if set_id_elem is not None else ""

    # drug_name: <manufacturedProduct>→<manufacturedProduct>→<name>
    name_elem = root.find(f".//{ns}manufacturedProduct/{ns}manufacturedProduct/{ns}name")
    metadata["drug_name"] = name_elem.text.strip() if name_elem is not None and name_elem.text else ""

    # manufacturer: <author>→<representedOrganization>→<name>
    mfg_elem = root.find(f".//{ns}author//{ns}representedOrganization/{ns}name")
    metadata["manufacturer"] = mfg_elem.text.strip() if mfg_elem is not None and mfg_elem.text else ""

    # dosage_form: <formCode displayName="TABLET"/>
    form_elem = root.find(f".//{ns}manufacturedProduct/{ns}manufacturedProduct/{ns}formCode")
    metadata["dosage_form"] = form_elem.get("displayName") if form_elem is not None else ""

    # ndc: codeSystem == 2.16.840.1.113883.6.69 的 code 属性集合
    ndc_codes = []
    for code_elem in root.findall(f".//{ns}manufacturedProduct/{ns}manufacturedProduct/{ns}code"):
        if code_elem.get("codeSystem") == "2.16.840.1.113883.6.69":
            ndc_codes.append(code_elem.get("code"))
    metadata["ndc"] = list(set(ndc_codes))

    # published_date: 文档级 <effectiveTime>，YYYYMMDD → YYYY-MM-DD
    eff_elem = root.find(f"./{ns}effectiveTime")
    raw_date = eff_elem.get("value") if eff_elem is not None else ""
    if raw_date and len(raw_date) == 8:
        metadata["published_date"] = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
    else:
        metadata["published_date"] = raw_date

    return metadata


def find_section_text(section):
    """查找 section 的文本元素，兼容两种 SPL 结构。

    优先取直接子 <text>（完整内容），fallback 到 <excerpt>/<highlight>/<text>（摘要版本）。

    Args:
        section: section XML 元素。

    Returns:
        包含正文的 text 元素；找不到时返回 None。
    """
    text_elem = section.find(f"./{ns}text")
    if text_elem is not None:
        return text_elem
    text_elem = section.find(f"./{ns}excerpt/{ns}highlight/{ns}text")
    return text_elem


def extract_sections(root):
    """提取所有顶层 section 及其嵌套子 section 的合并文本。

    Args:
        root: XML 根节点。

    Returns:
        list，每个元素为 {code, name, content, subsections} 字典。
    """
    sections = []

    top_sections = root.findall(f".//{ns}structuredBody/{ns}component/{ns}section")

    for section in top_sections:
        code_elem = section.find(f"./{ns}code")
        if code_elem is None:
            continue
        section_code = code_elem.get("code", "")
        section_name = code_elem.get("displayName", "")

        text_elem = find_section_text(section)
        content = extract_text(text_elem)

        subsections = []
        for sub_comp in section.findall(f"./{ns}component/{ns}section"):
            sub_code = sub_comp.find(f"./{ns}code")
            sub_title_elem = sub_comp.find(f"./{ns}title")

            if sub_code is not None:
                sub_display = sub_code.get("displayName", "")
                if sub_display == "SPL UNCLASSIFIED SECTION":
                    sub_display = sub_title_elem.text.strip() if sub_title_elem is not None and sub_title_elem.text else ""
            else:
                sub_display = sub_title_elem.text.strip() if sub_title_elem is not None and sub_title_elem.text else ""

            sub_text_elem = find_section_text(sub_comp)
            sub_content = extract_text(sub_text_elem)
            if sub_content:
                content += "\n" + sub_content

            if sub_display:
                subsections.append(sub_display)

        if not content.strip():
            continue

        sections.append({
            "code": section_code,
            "name": section_name,
            "content": content.strip(),
            "subsections": subsections,
        })

    return sections


def parse_drug_label(xml_path):
    """解析单个药品说明书 XML 为结构化字典。

    Args:
        xml_path: 药品 SPL XML 文件路径。

    Returns:
        dict，包含元数据字段与 sections 列表。
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    result = extract_metadata(root)
    result["sections"] = extract_sections(root)

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python xml_parser.py <xml_path> [output_dir]")
        sys.exit(1)

    xml_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./data/drug_labels"

    result = parse_drug_label(xml_path)

    output_name = result.get("set_id") or os.path.splitext(os.path.basename(xml_path))[0]
    output_path = os.path.join(output_dir, f"{output_name}.json")

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Parsed: {result['drug_name']} | {len(result['sections'])} sections → {output_path}")
