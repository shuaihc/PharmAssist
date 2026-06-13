"""药品 Label JSON 加载器：将结构化 JSON 转为 LlamaIndex Document 列表。"""

from llama_index.core import Document
import glob
import json
import os

def load_documents_from_json(json_dir):
    """从指定目录读取所有药品 Label JSON 文件并展开为 Document 列表。

    每个 section 生成一个 Document，metadata 中记录所属药物名、section 名与 subsection 信息，
    便于 RAG 检索后做引用溯源。

    Args:
        json_dir: 存放药品 Label JSON 文件的目录路径。

    Returns:
        Document 列表，每个 Document 对应一个药品 section。
    """
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    documents = []

    for json_file in json_files:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        drug_name = data["drug_name"]
        for section in data["sections"]:
            sec_name = section["name"]
            text = f"{section['name']}\n{section['content']}"
            doc_id = f"{drug_name}_{sec_name}"
            documents.append(Document(
                doc_id=doc_id,
                text=text,
                metadata={"drug": drug_name, "section_name": sec_name, "subsections":section["subsections"]}
                )
            )

    return documents

if __name__ == "__main__":
    json_dir = "./data/drug_labels/"
    documents = load_documents_from_json(json_dir)
    print(f"Total documents: {len(documents)}")
    print(f"First doc text[:200]: {documents[0].text[:200]}")
    print(f"First doc metadata: {documents[0].metadata}")