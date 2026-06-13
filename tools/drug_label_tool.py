"""药品 Label 查询工具：将 RAG 引擎包装为 Agent 可调用的工具。"""

from typing import Optional

from langchain_core.tools import tool

# 模块级 RAG 引擎单例，由 ResearchAgent 启动时通过 set_rag_engine 注入
_rag_engine = None


def set_rag_engine(rag_engine):
    """注入 RAG 引擎实例到模块级单例。

    Args:
        rag_engine: 已构建的 RAGEngine 实例。
    """
    global _rag_engine
    _rag_engine = rag_engine


@tool
def lookup_drug_label(query: str) -> str:
    """Look up information from FDA-approved drug labels stored locally.

    Use this tool when the question is about:
      - a specific drug's approved indications, dosing, or contraindications
      - known drug interactions documented in the label
      - warnings, precautions, or adverse reactions in the label
      - pharmacokinetics or mechanism of action

    Do NOT use this tool for:
      - recent clinical trials or post-approval safety updates (use search_pubmed)
      - comparisons across drugs not all covered by the loaded labels

    The set of locally loaded drugs is determined by the index built at startup;
    if the queried drug is not loaded the retriever will return low-similarity
    chunks and you should treat that as "no usable evidence" from this tool.

    Args:
        query: Natural language question about a drug.
            Example: "What are clopidogrel's contraindications?"

    Returns:
        A summary based on label content, with drug name and section cited.
    """
    if _rag_engine is None:
        return "[Tool error] RAG engine not initialized. Call set_rag_engine() first."

    response = _rag_engine.query(query)

    # 把 sources 拼回答案末尾——Agent 后续可以基于这些引用做溯源
    sources = response.source_nodes
    if sources:
        cite_lines = []
        for s in sources[:3]:
            drug = s.get("drug", "?")
            section = s.get("section_name", "?")
            cite_lines.append(f"  - {drug} / {section}")
        cite_block = "\n".join(cite_lines)
        return f"{response.response}\n\nSources:\n{cite_block}"

    return response.response
