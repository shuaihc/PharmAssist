"""RAG 引擎冒烟测试：查询单个示例问题并打印答案与引用来源。"""

from engines.rag_engine import get_query_engine

engine = get_query_engine("data/drug_labels", "storage")

response = engine.query("What are the drug interactions of clopidogrel?")
print("Answer:", response.response)
print("\nSources:")
for src in response.source_nodes:
    print(f"  - {src['drug']} / {src['section_name']}")