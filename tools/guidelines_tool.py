"""治疗指南查询工具：占位实现，生产环境应对接 UpToDate / NCCN / AHA / ESC 等指南数据源。"""

from langchain_core.tools import tool


@tool
def get_treatment_guidelines(condition: str, context: str = "") -> str:
    """Look up clinical treatment guidelines for a medical condition.

    Use this tool when the question asks about:
      - first-line, second-line, or alternative treatments for a condition
      - guideline-recommended dosing or monitoring protocols
      - special populations (e.g., CYP2C19 poor metabolizers, renal impairment)
      - expert consensus recommendations

    Args:
        condition: The medical condition or clinical scenario.
            Example: "acute coronary syndrome with CYP2C19 poor metabolism"
        context: Optional additional clinical context (e.g., patient population).

    Returns:
        A summary of relevant guideline recommendations. (Currently placeholder —
        production deployment would connect to UpToDate / NCCN / AHA APIs.)
    """
    return (
        f"[Tool not implemented in this demo] Treatment guidelines for "
        f"{condition!r} would be retrieved here in production. The architectural "
        f"decision to separate this from PubMed search reflects that consensus "
        f"guidelines are a curated information source, distinct from raw literature."
    )
