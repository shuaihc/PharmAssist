"""药物相互作用查询工具：基于本地 mock 数据集，生产环境应替换为 DrugBank / RxNav 等结构化药物数据库。"""

from typing import Optional

from langchain_core.tools import tool

# 已加载药物的常见相互作用，来源 FDA label / DrugBank。使用 frozenset 作为键以支持双向查询
_INTERACTIONS = {
    frozenset({"clopidogrel", "omeprazole"}): {
        "severity": "Major",
        "mechanism": "Omeprazole inhibits CYP2C19, reducing conversion of clopidogrel to its active metabolite.",
        "clinical_effect": "Reduced antiplatelet effect; increased risk of cardiovascular events.",
        "recommendation": "Avoid concomitant use. Consider pantoprazole as an alternative PPI.",
    },
    frozenset({"clopidogrel", "warfarin"}): {
        "severity": "Major",
        "mechanism": "Additive effects on hemostasis (antiplatelet + anticoagulant).",
        "clinical_effect": "Significantly increased risk of bleeding.",
        "recommendation": "Combination should be avoided unless clearly indicated; monitor closely if used.",
    },
    frozenset({"clopidogrel", "nsaids"}): {
        "severity": "Moderate",
        "mechanism": "Additive antiplatelet effects and direct GI mucosal damage from NSAIDs.",
        "clinical_effect": "Increased risk of GI bleeding.",
        "recommendation": "Use lowest effective NSAID dose; consider gastroprotection.",
    },
    frozenset({"lisinopril", "potassium"}): {
        "severity": "Moderate",
        "mechanism": "ACE inhibitors reduce aldosterone, decreasing potassium excretion.",
        "clinical_effect": "Risk of hyperkalemia, especially with K+ supplements or K+-sparing diuretics.",
        "recommendation": "Monitor serum potassium; avoid routine K+ supplementation.",
    },
    frozenset({"lisinopril", "nsaids"}): {
        "severity": "Moderate",
        "mechanism": "NSAIDs blunt the antihypertensive effect of ACE inhibitors and may worsen renal function.",
        "clinical_effect": "Reduced BP control; risk of acute kidney injury in elderly or volume-depleted patients.",
        "recommendation": "Monitor BP and renal function; ensure adequate hydration.",
    },
    frozenset({"metformin", "contrast_media"}): {
        "severity": "Major",
        "mechanism": "Iodinated contrast can cause acute kidney injury, leading to metformin accumulation.",
        "clinical_effect": "Risk of lactic acidosis.",
        "recommendation": "Hold metformin at time of or prior to contrast procedure if eGFR < 60; reassess renal function 48h post.",
    },
    frozenset({"atorvastatin", "clarithromycin"}): {
        "severity": "Major",
        "mechanism": "Clarithromycin is a strong CYP3A4 inhibitor, increasing atorvastatin exposure.",
        "clinical_effect": "Risk of myopathy and rhabdomyolysis.",
        "recommendation": "Avoid combination; if necessary, limit atorvastatin to 20 mg/day.",
    },
    frozenset({"atorvastatin", "grapefruit"}): {
        "severity": "Moderate",
        "mechanism": "Grapefruit inhibits intestinal CYP3A4, increasing atorvastatin bioavailability.",
        "clinical_effect": "Increased risk of muscle-related adverse effects.",
        "recommendation": "Limit grapefruit juice to small amounts (< 1 quart/day).",
    },
}


@tool
def get_drug_interactions(drug_a: str, drug_b: str) -> str:
    """Look up known drug-drug interactions between two drugs.

    Use this tool when the question explicitly asks about whether two specific
    drugs (or a drug and a substance like grapefruit, NSAIDs, contrast media)
    have a clinically significant interaction.

    Args:
        drug_a: First drug name (case insensitive). Example: "clopidogrel"
        drug_b: Second drug name (case insensitive). Example: "omeprazole"

    Returns:
        Severity, mechanism, clinical effect, and recommendation. Or a message
        indicating no documented interaction in the local database.
    """
    a = drug_a.strip().lower()
    b = drug_b.strip().lower()
    key = frozenset({a, b})

    if key not in _INTERACTIONS:
        return (
            f"No documented interaction between {drug_a!r} and {drug_b!r} in the "
            f"local database. Note: absence of an interaction here does not "
            f"guarantee none exists in clinical practice — consult a comprehensive "
            f"drug interaction database for definitive answers."
        )

    info = _INTERACTIONS[key]
    return (
        f"Interaction: {drug_a} + {drug_b}\n"
        f"  Severity: {info['severity']}\n"
        f"  Mechanism: {info['mechanism']}\n"
        f"  Clinical effect: {info['clinical_effect']}\n"
        f"  Recommendation: {info['recommendation']}"
    )
