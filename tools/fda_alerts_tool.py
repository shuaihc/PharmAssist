"""FDA 安全警告查询工具：占位实现，生产环境应对接 OpenFDA / MedWatch。"""

from langchain_core.tools import tool


@tool
def get_fda_alerts(drug_name: str) -> str:
    """Look up recent FDA safety alerts and post-marketing communications for a drug.

    Use this tool when the question asks about:
      - recent FDA safety updates, warnings, or labeling changes
      - post-marketing safety signals
      - MedWatch reports or drug recalls
      - regulatory actions issued AFTER the drug's original approval

    Args:
        drug_name: Generic or brand name of the drug.

    Returns:
        A summary of recent FDA safety communications. (Currently placeholder —
        production deployment would connect to OpenFDA or MedWatch APIs.)
    """
    return (
        f"[Tool not implemented in this demo] FDA safety alerts for {drug_name!r} "
        f"would be retrieved here in production. The architectural decision to "
        f"include this as a distinct tool reflects that FDA post-marketing data is "
        f"a separate information source from drug labels and PubMed literature."
    )
