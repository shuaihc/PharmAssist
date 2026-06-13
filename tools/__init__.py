"""Research Agent 工具集，对外暴露 ALL_TOOLS 列表供 LangGraph 绑定。"""

from .pubmed_tool import search_pubmed
from .drug_label_tool import lookup_drug_label, set_rag_engine
from .drug_interactions_tool import get_drug_interactions
from .fda_alerts_tool import get_fda_alerts
from .guidelines_tool import get_treatment_guidelines

ALL_TOOLS = [
    search_pubmed,
    lookup_drug_label,
    get_drug_interactions,
    get_fda_alerts,
    get_treatment_guidelines,
]
