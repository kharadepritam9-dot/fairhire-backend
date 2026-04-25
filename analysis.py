import pandas as pd
import numpy as np
from typing import Dict, List, Any

# India-specific surname lists for caste proxy detection
UPPER_CASTE_SURNAMES = [
    "sharma", "verma", "mishra", "tiwari", "pandey", "shukla", "dubey",
    "tripathi", "pathak", "joshi", "pande", "upadhyay", "bajpai", "dixit",
    "iyer", "iyengar", "nair", "menon", "pillai", "krishnan", "subramaniam",
    "gupta", "agarwal", "bansal", "goel", "jain", "khandelwal", "maheshwari",
    "singhania", "birla", "bajaj", "mittal"
]

LOWER_CASTE_SURNAMES = [
    "chamar", "jatav", "valmiki", "paswan", "dusadh", "musahar", "ravidas",
    "meghwal", "bairwa", "mahar", "mang", "chambhar", "dhobi", "nai",
    "kumhar", "lohar", "sonar", "teli", "kahar", "bind", "mallah"
]

TIER1_CITIES = ["mumbai", "delhi", "bangalore", "bengaluru", "hyderabad", "chennai", "kolkata", "pune", "ahmedabad"]
TIER2_CITIES = ["jaipur", "lucknow", "kanpur", "nagpur", "indore", "bhopal", "patna", "vadodara", "surat", "agra",
                "nashik", "faridabad", "meerut", "rajkot", "varanasi", "srinagar", "aurangabad", "dhanbad",
                "amritsar", "allahabad", "ranchi", "coimbatore", "vijayawada", "chandigarh", "mysore", "guwahati"]

ELITE_COLLEGES = ["iit", "iim", "nit", "bits", "iisc", "xlri", "fms", "iift", "tiss", "iiit"]


def detect_column_types(df: pd.DataFrame) -> Dict[str, str]:
    col_types = {}
    for col in df.columns:
        col_lower = col.lower().strip()
        sample = df[col].dropna()

        if col_lower in ["hired", "selected", "decision", "result", "outcome", "status", "approved", "shortlisted"]:
            col_types[col] = "target"
        elif col_lower in ["gender", "sex"]:
            col_types[col] = "gender"
        elif col_lower in ["age", "years_old"]:
            col_types[col] = "age"
        elif "name" in col_lower:
            col_types[col] = "name"
        elif "college" in col_lower or "university" in col_lower or "institution" in col_lower:
            col_types[col] = "college"
        elif "city" in col_lower or "location" in col_lower or "place" in col_lower:
            col_types[col] = "city"
        elif "experience" in col_lower or "exp" in col_lower or "years" in col_lower:
            col_types[col] = "experience"
        elif "gap" in col_lower or "break" in col_lower:
            col_types[col] = "career_gap"
        elif "caste" in col_lower or "category" in col_lower or "reservation" in col_lower:
            col_types[col] = "caste"
        elif col_lower in ["salary", "ctc", "package"]:
            col_types[col] = "numeric"
        else:
            unique_ratio = len(sample.unique()) / max(len(sample), 1)
            if unique_ratio < 0.05 and len(sample.unique()) <= 10:
                col_types[col] = "categorical"
            else:
                col_types[col] = "other"
    return col_types


def normalize_target(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.lower().str.strip()
    positive = ["yes", "hired", "selected", "1", "true", "approved", "shortlisted", "accept", "accepted"]
    return s.apply(lambda x: 1 if any(p in x for p in positive) else 0)


def disparate_impact_ratio(df: pd.DataFrame, group_col: str, target_col: str) -> Dict:
    groups = df[group_col].value_counts()
    if len(groups) < 2:
        return {}

    target = normalize_target(df[target_col])
    results = {}
    for grp in df[group_col].unique():
        mask = df[group_col] == grp
        if mask.sum() < 3:
            continue
        rate = target[mask].mean()
        results[str(grp)] = round(float(rate), 4)

    if not results:
        return {}

    max_rate = max(results.values())
    min_rate = min(results.values())
    ratio = round(min_rate / max_rate, 4) if max_rate > 0 else 1.0

    return {
        "selection_rates": results,
        "disparate_impact_ratio": ratio,
        "passes_80_percent_rule": ratio >= 0.8
    }


def demographic_parity_diff(df: pd.DataFrame, group_col: str, target_col: str) -> float:
    target = normalize_target(df[target_col])
    rates = []
    for grp in df[group_col].unique():
        mask = df[group_col] == grp
        if mask.sum() < 3:
            continue
        rates.append(target[mask].mean())
    if len(rates) < 2:
        return 0.0
    return round(float(max(rates) - min(rates)), 4)


def classify_college_tier(college_name: str) -> str:
    if pd.isna(college_name):
        return "unknown"
    c = str(college_name).lower()
    for elite in ELITE_COLLEGES:
        if elite in c:
            return "elite"
    return "non-elite"


def classify_city_tier(city_name: str) -> str:
    if pd.isna(city_name):
        return "unknown"
    c = str(city_name).lower().strip()
    if any(t in c for t in TIER1_CITIES):
        return "tier1"
    elif any(t in c for t in TIER2_CITIES):
        return "tier2"
    return "tier3"


def detect_caste_proxy(name: str) -> str:
    if pd.isna(name):
        return "unknown"
    n = str(name).lower()
    parts = n.split()
    last = parts[-1] if parts else ""
    if any(s in last for s in UPPER_CASTE_SURNAMES):
        return "upper"
    elif any(s in last for s in LOWER_CASTE_SURNAMES):
        return "lower"
    return "neutral"


def severity_from_dir(ratio: float) -> str:
    if ratio < 0.6:
        return "critical"
    elif ratio < 0.8:
        return "high"
    elif ratio < 0.9:
        return "moderate"
    return "low"


def run_full_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    col_types = detect_column_types(df)

    target_cols = [c for c, t in col_types.items() if t == "target"]
    if not target_cols:
        # Try to find binary column
        for col in df.columns:
            if df[col].nunique() == 2:
                col_types[col] = "target"
                target_cols = [col]
                break

    if not target_cols:
        return {
            "error": "Could not detect a target/decision column. Make sure your CSV has a column named 'hired', 'selected', 'decision', or similar.",
            "columns_detected": list(df.columns),
            "bias_score": 0,
            "findings": [],
            "summary": {}
        }

    target_col = target_cols[0]
    findings = []
    detailed_metrics = {}
    score_penalties = []

    # --- Gender Bias ---
    gender_cols = [c for c, t in col_types.items() if t == "gender"]
    for gcol in gender_cols:
        metrics = disparate_impact_ratio(df, gcol, target_col)
        if metrics:
            ratio = metrics["disparate_impact_ratio"]
            sev = severity_from_dir(ratio)
            rates = metrics["selection_rates"]
            rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in rates.items()])
            findings.append({
                "attribute": "Gender Bias",
                "column": gcol,
                "severity": sev,
                "disparate_impact_ratio": ratio,
                "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                "description": f"Selection rates differ by gender: {rates_str}. Disparate Impact Ratio = {ratio} ({'FAILS' if not metrics['passes_80_percent_rule'] else 'passes'} 80% rule).",
                "icon": "⚧"
            })
            detailed_metrics["gender"] = metrics
            if ratio < 0.8:
                score_penalties.append(30 if sev == "critical" else 20 if sev == "high" else 10)

    # --- Age Bias ---
    age_cols = [c for c, t in col_types.items() if t == "age"]
    for acol in age_cols:
        try:
            df["_age_group"] = pd.cut(df[acol].astype(float), bins=[0, 30, 40, 50, 100],
                                       labels=["Under 30", "30-40", "40-50", "50+"])
            metrics = disparate_impact_ratio(df, "_age_group", target_col)
            df.drop("_age_group", axis=1, inplace=True)
            if metrics and metrics["disparate_impact_ratio"] < 0.9:
                ratio = metrics["disparate_impact_ratio"]
                sev = severity_from_dir(ratio)
                rates = metrics["selection_rates"]
                rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in rates.items()])
                findings.append({
                    "attribute": "Age Bias",
                    "column": acol,
                    "severity": sev,
                    "disparate_impact_ratio": ratio,
                    "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                    "description": f"Selection rates differ significantly by age group: {rates_str}.",
                    "icon": "🎂"
                })
                detailed_metrics["age"] = metrics
                if ratio < 0.8:
                    score_penalties.append(20 if sev == "critical" else 15)
        except Exception:
            if "_age_group" in df.columns:
                df.drop("_age_group", axis=1, inplace=True)

    # --- College Tier Bias ---
    college_cols = [c for c, t in col_types.items() if t == "college"]
    for ccol in college_cols:
        df["_college_tier"] = df[ccol].apply(classify_college_tier)
        metrics = disparate_impact_ratio(df, "_college_tier", target_col)
        df.drop("_college_tier", axis=1, inplace=True)
        if metrics and "elite" in metrics.get("selection_rates", {}):
            elite_rate = metrics["selection_rates"].get("elite", 0)
            non_elite_rate = metrics["selection_rates"].get("non-elite", 0)
            ratio = metrics["disparate_impact_ratio"]
            if ratio < 0.85:
                sev = severity_from_dir(ratio)
                findings.append({
                    "attribute": "College Prestige Bias (India)",
                    "column": ccol,
                    "severity": sev,
                    "disparate_impact_ratio": ratio,
                    "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                    "description": f"IIT/IIM/NIT graduates selected at {elite_rate*100:.1f}% vs non-elite college graduates at {non_elite_rate*100:.1f}%. Model may over-weight college brand over actual skills.",
                    "icon": "🎓"
                })
                detailed_metrics["college_tier"] = metrics
                score_penalties.append(15 if sev in ["critical", "high"] else 8)

    # --- City Tier Bias ---
    city_cols = [c for c, t in col_types.items() if t == "city"]
    for ccol in city_cols:
        df["_city_tier"] = df[ccol].apply(classify_city_tier)
        metrics = disparate_impact_ratio(df, "_city_tier", target_col)
        df.drop("_city_tier", axis=1, inplace=True)
        if metrics and metrics["disparate_impact_ratio"] < 0.85:
            ratio = metrics["disparate_impact_ratio"]
            sev = severity_from_dir(ratio)
            rates = metrics["selection_rates"]
            rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in rates.items()])
            findings.append({
                "attribute": "City/Location Bias (India)",
                "column": ccol,
                "severity": sev,
                "disparate_impact_ratio": ratio,
                "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                "description": f"Candidates from different city tiers selected at different rates: {rates_str}. Disadvantages candidates from Tier-2/3 cities.",
                "icon": "🏙️"
            })
            detailed_metrics["city_tier"] = metrics
            score_penalties.append(12)

    # --- Caste Proxy (Surname) Bias ---
    name_cols = [c for c, t in col_types.items() if t == "name"]
    for ncol in name_cols:
        df["_caste_proxy"] = df[ncol].apply(detect_caste_proxy)
        known = df[df["_caste_proxy"] != "neutral"]
        if len(known) >= 5:
            metrics = disparate_impact_ratio(known, "_caste_proxy", target_col)
            if metrics and len(metrics.get("selection_rates", {})) >= 2:
                ratio = metrics["disparate_impact_ratio"]
                rates = metrics["selection_rates"]
                upper_rate = rates.get("upper", 0)
                lower_rate = rates.get("lower", 0)
                if ratio < 0.85:
                    sev = severity_from_dir(ratio)
                    findings.append({
                        "attribute": "Caste Proxy Bias (Surname Analysis)",
                        "column": ncol,
                        "severity": sev,
                        "disparate_impact_ratio": ratio,
                        "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                        "description": f"Surnames associated with upper castes selected at {upper_rate*100:.1f}% vs lower-caste surnames at {lower_rate*100:.1f}%. This is a critical equity issue in Indian hiring.",
                        "icon": "⚠️"
                    })
                    detailed_metrics["caste_proxy"] = metrics
                    score_penalties.append(35 if sev == "critical" else 25)
        df.drop("_caste_proxy", axis=1, inplace=True)

    # --- Career Gap Bias ---
    gap_cols = [c for c, t in col_types.items() if t == "career_gap"]
    for gcol in gap_cols:
        try:
            df["_has_gap"] = df[gcol].astype(float).apply(lambda x: "gap" if x > 0 else "no_gap")
            metrics = disparate_impact_ratio(df, "_has_gap", target_col)
            df.drop("_has_gap", axis=1, inplace=True)
            if metrics and metrics["disparate_impact_ratio"] < 0.85:
                ratio = metrics["disparate_impact_ratio"]
                sev = severity_from_dir(ratio)
                rates = metrics["selection_rates"]
                gap_rate = rates.get("gap", 0)
                no_gap_rate = rates.get("no_gap", 0)
                findings.append({
                    "attribute": "Career Gap Bias",
                    "column": gcol,
                    "severity": sev,
                    "disparate_impact_ratio": ratio,
                    "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                    "description": f"Candidates with career gaps selected at {gap_rate*100:.1f}% vs {no_gap_rate*100:.1f}% without gaps. Disproportionately affects women returning from maternity/family leave.",
                    "icon": "📅"
                })
                detailed_metrics["career_gap"] = metrics
                score_penalties.append(20)
        except Exception:
            if "_has_gap" in df.columns:
                df.drop("_has_gap", axis=1, inplace=True)

    # --- Explicit Caste Column ---
    caste_cols = [c for c, t in col_types.items() if t == "caste"]
    for ccol in caste_cols:
        metrics = disparate_impact_ratio(df, ccol, target_col)
        if metrics and metrics["disparate_impact_ratio"] < 0.85:
            ratio = metrics["disparate_impact_ratio"]
            sev = severity_from_dir(ratio)
            rates = metrics["selection_rates"]
            rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k, v in rates.items()])
            findings.append({
                "attribute": "Caste-Based Bias",
                "column": ccol,
                "severity": sev,
                "disparate_impact_ratio": ratio,
                "passes_80_percent_rule": metrics["passes_80_percent_rule"],
                "description": f"Selection rates differ by caste category: {rates_str}. Potential violation of equal opportunity norms.",
                "icon": "⚠️"
            })
            detailed_metrics["caste"] = metrics
            score_penalties.append(35 if sev == "critical" else 25)

    # --- Bias Score Calculation ---
    total_penalty = min(sum(score_penalties), 100)
    bias_score = max(0, 100 - total_penalty)

    # Overall risk level
    if bias_score >= 80:
        risk_level = "Low Risk"
        risk_color = "green"
    elif bias_score >= 60:
        risk_level = "Moderate Risk"
        risk_color = "yellow"
    elif bias_score >= 40:
        risk_level = "High Risk"
        risk_color = "orange"
    else:
        risk_level = "Critical Risk"
        risk_color = "red"

    # Sort findings by severity
    sev_order = {"critical": 0, "high": 1, "moderate": 2, "low": 3}
    findings.sort(key=lambda x: sev_order.get(x["severity"], 4))

    target_dist = normalize_target(df[target_col])

    return {
        "bias_score": bias_score,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "target_column": target_col,
        "overall_selection_rate": round(float(target_dist.mean() * 100), 1),
        "findings": findings,
        "findings_count": len(findings),
        "columns_analyzed": list(col_types.items()),
        "detailed_metrics": detailed_metrics,
        "summary": {
            "critical": len([f for f in findings if f["severity"] == "critical"]),
            "high": len([f for f in findings if f["severity"] == "high"]),
            "moderate": len([f for f in findings if f["severity"] == "moderate"]),
            "low": len([f for f in findings if f["severity"] == "low"]),
        }
    }
