"""PubMed 文献检索工具：通过 NCBI E-utilities API 检索医学文献。"""

import time
from typing import Optional
import xml.etree.ElementTree as ET

import requests
from langchain_core.tools import tool

# NCBI 要求 API 调用方提供 email/tool 标识用于联系（不做强校验），仅在怀疑滥用时使用。
# 默认上限 3 req/s，本项目调用频次远低于该限制。
PUBMED_EMAIL = "pharmassist-demo@example.com"  ## 请替换为实际联系邮箱，或保持默认以示演示用途
PUBMED_TOOL = "PharmAssist"

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


@tool
def search_pubmed(query: str, max_results: int = 5) -> str:
    """Search PubMed for medical literature relevant to a query.

    Use this tool when the question requires:
      - recent clinical trials or randomized controlled trials
      - meta-analyses or systematic reviews
      - real-world evidence or post-marketing studies
      - comparisons across drugs that go beyond a single drug's label

    Args:
        query: Natural language search query. Be specific — include drug names,
            condition, study type, or population if relevant.
            Examples: "clopidogrel bleeding risk vs prasugrel"
                      "lisinopril angioedema black patients"
        max_results: Maximum number of articles to return (default 5, max 10).

    Returns:
        A formatted string with article titles, authors, year, and abstracts.
    """
    max_results = min(max_results, 10)

    try:
        # Step 1: esearch — query → PMID 列表
        esearch_params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance",
            "email": PUBMED_EMAIL,
            "tool": PUBMED_TOOL,
        }
        r = requests.get(ESEARCH_URL, params=esearch_params, timeout=30)
        r.raise_for_status()
        pmids = r.json().get("esearchresult", {}).get("idlist", [])

        if not pmids:
            return f"No PubMed articles found for query: {query!r}"

        # NCBI 礼貌 sleep——免费用户上限 3 req/s
        time.sleep(0.34)

        # Step 2: efetch — PMID 列表 → 摘要 XML
        efetch_params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "rettype": "abstract",
            "retmode": "xml",
            "email": PUBMED_EMAIL,
            "tool": PUBMED_TOOL,
        }
        r = requests.get(EFETCH_URL, params=efetch_params, timeout=30)
        r.raise_for_status()

        return _format_articles(r.content)

    except requests.exceptions.RequestException as e:
        return f"[PubMed API error] {type(e).__name__}: {e}"


def _format_articles(xml_content: bytes) -> str:
    """将 efetch 返回的 XML 解析为对 LLM 友好的纯文本格式。

    Args:
        xml_content: efetch 接口返回的 PubMed XML 字节串。

    Returns:
        每篇文献以 "标题 / 作者 / 年份 / PMID / 摘要" 格式拼接的字符串。
    """
    root = ET.fromstring(xml_content)
    articles = []

    for i, art in enumerate(root.findall(".//PubmedArticle"), 1):
        title_el = art.find(".//ArticleTitle")
        title = title_el.text if title_el is not None and title_el.text else "(no title)"

        # 摘要可能由多段 AbstractText 组成（Background/Methods/Results/Conclusions）
        abstract_parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            text = ab.text or ""
            abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = " ".join(abstract_parts) or "(no abstract available)"

        year_el = art.find(".//PubDate/Year")
        year = year_el.text if year_el is not None and year_el.text else "n.d."

        # 取前 3 位作者足够标识来源
        authors = []
        for au in art.findall(".//Author")[:3]:
            ln = au.find("LastName")
            fn = au.find("ForeName")
            if ln is not None:
                authors.append(f"{ln.text} {fn.text[0] if fn is not None and fn.text else ''}".strip())
        author_str = ", ".join(authors) + (" et al." if len(art.findall(".//Author")) > 3 else "")

        pmid_el = art.find(".//PMID")
        pmid = pmid_el.text if pmid_el is not None else "?"

        articles.append(
            f"[{i}] {title}\n"
            f"    Authors: {author_str or '(unknown)'}\n"
            f"    Year: {year} | PMID: {pmid}\n"
            f"    Abstract: {abstract[:800]}{'...' if len(abstract) > 800 else ''}"
        )

    if not articles:
        return "(PubMed returned no parseable articles)"

    return "\n\n".join(articles)
