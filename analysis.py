import pandas as pd
import numpy as np
from typing import Dict, List, Any

UPPER_CASTE_SURNAMES = [
    "sharma", "verma", "mishra", "tiwari", "pandey", "shukla", "dubey",
    "tripathi", "pathak", "joshi", "pande", "upadhyay", "bajpai", "dixit",
    "iyer", "iyengar", "nair", "menon", "pillai", "krishnan", "subramaniam",
    "gupta", "agarwal", "bansal", "goel", "jain", "khandelwal", "maheshwari",
    "singhania", "birla", "bajaj", "mittal", "bhat", "kaul", "dhar",
    "thakur", "rajput", "chauhan", "rana", "rathore", "shekhawat"
]

LOWER_CASTE_SURNAMES = [
    "chamar", "jatav", "valmiki", "paswan", "dusadh", "musahar", "ravidas",
    "meghwal", "bairwa", "mahar", "mang", "chambhar", "dhobi", "nai",
    "kumhar", "lohar", "sonar", "teli", "kahar", "bind", "mallah", "koli",
    "bharti", "gautam", "bauddh"
]

TIER1_CITIES = ["mumbai", "delhi", "bangalore", "bengaluru", "hyderabad", "chennai", "kolkata", "pune", "ahmedabad"]
TIER2_CITIES = ["jaipur", "lucknow", "kanpur", "nagpur", "indore", "bhopal", "patna", "vadodara", "surat",
                "nashik", "faridabad", "meerut", "rajkot", "varanasi", "aurangabad", "ranchi", "coimbatore",
                "vijayawada", "chandigarh", "mysore", "guwahati", "kochi"]

ELITE_COLLEGES = ["iit", "iim", "nit", "bits", "iisc", "xlri", "fms", "iift", "tiss", "iiit",
                  "srcc", "st. stephen", "miranda", "presidency", "loyola", "vit", "manipal"]


def detect_column_types(df: pd.DataFrame) -> Dict[str, str]:
    col_types = {}
    for col in df.columns:
        cl = col.lower().strip().replace(" ", "_").replace("-", "_")
        sample = df[col].dropna()
        if len(sample) == 0:
            col_types[col] = "empty"
            continue
        if any(k in cl for k in ["hired", "selected", "decision", "result", "outcome",
                                   "status", "approved", "shortlisted", "offer", "pass", "accept"]):
            col_types[col] = "target"
        elif any(k in cl for k in ["gender", "sex"]):
            col_types[col] = "gender"
        elif any(k in cl for k in ["age", "years_old", "dob"]):
            col_types[col] = "age"
        elif any(k in cl for k in ["name", "candidate", "applicant"]):
            col_types[col] = "name"
        elif any(k in cl for k in ["college", "university", "institution", "school", "degree", "education"]):
            col_types[col] = "college"
        elif any(k in cl for k in ["city", "location", "place", "hometown", "region", "state"]):
            col_types[col] = "city"
        elif any(k in cl for k in ["experience", "exp", "years_exp", "work_exp", "yoe"]):
            col_types[col] = "experience"
        elif any(k in cl for k in ["gap", "break", "career_gap", "employment_gap"]):
            col_types[col] = "career_gap"
        elif any(k in cl for k in ["caste", "category", "reservation", "sc_st", "obc"]):
            col_types[col] = "caste"
        elif any(k in cl for k in ["religion", "faith", "community"]):
            col_types[col] = "religion"
        else:
            unique_ratio = len(sample.unique()) / max(len(sample), 1)
            if unique_ratio < 0.15 and 2 <= len(sample.unique()) <= 8:
                col_types[col] = "categorical"
            elif pd.api.types.is_numeric_dtype(sample):
                col_types[col] = "numeric"
            else:
                col_types[col] = "text"
    return col_types


def normalize_target(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.lower().str.strip()
    pos = ["yes", "hired", "selected", "1", "true", "approved", "shortlisted",
           "accept", "accepted", "pass", "passed", "offer", "offered", "y"]
    return s.apply(lambda x: 1 if any(p == x or p in x for p in pos) else 0)


def compute_dir(df: pd.DataFrame, group_col: str, target_col: str) -> Dict:
    target = normalize_target(df[target_col])
    results = {}
    for grp in df[group_col].dropna().unique():
        mask = df[group_col] == grp
        if mask.sum() < 3:
            continue
        rate = float(target[mask].mean())
        results[str(grp)] = round(rate, 4)
    if len(results) < 2:
        return {}
    max_rate = max(results.values())
    min_rate = min(results.values())
    if max_rate == 0:
        return {}
    ratio = round(min_rate / max_rate, 4)
    return {
        "selection_rates": results,
        "disparate_impact_ratio": ratio,
        "passes_80_percent_rule": ratio >= 0.8,
        "favored_group": max(results, key=results.get),
        "disadvantaged_group": min(results, key=results.get),
        "dir_percent": round(ratio * 100, 1)
    }


def severity_from_dir(ratio: float) -> str:
    if ratio < 0.5:
        return "critical"
    elif ratio < 0.7:
        return "high"
    elif ratio < 0.8:
        return "moderate"
    return "low"


def classify_college_tier(c):
    if pd.isna(c): return "unknown"
    c = str(c).lower()
    for e in ELITE_COLLEGES:
        if e in c: return "elite"
    return "non-elite"


def classify_city_tier(c):
    if pd.isna(c): return "unknown"
    c = str(c).lower().strip()
    if any(t in c for t in TIER1_CITIES): return "tier1"
    if any(t in c for t in TIER2_CITIES): return "tier2"
    return "tier3"


def detect_caste_proxy(name):
    if pd.isna(name): return "unknown"
    n = str(name).lower()
    parts = n.split()
    for part in parts:
        if any(s == part or part.endswith(s) for s in LOWER_CASTE_SURNAMES):
            return "lower"
    for part in parts:
        if any(s == part or part.endswith(s) for s in UPPER_CASTE_SURNAMES):
            return "upper"
    return "neutral"


def make_finding(attribute, column, severity, m, description, icon, recommendation):
    return {
        "attribute": attribute, "column": column, "severity": severity,
        "disparate_impact_ratio": m.get("disparate_impact_ratio", 0),
        "dir_percent": m.get("dir_percent", 0),
        "passes_80_percent_rule": m.get("passes_80_percent_rule", False),
        "selection_rates": m.get("selection_rates", {}),
        "favored_group": m.get("favored_group", ""),
        "disadvantaged_group": m.get("disadvantaged_group", ""),
        "description": description, "recommendation": recommendation, "icon": icon
    }


def run_full_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    df.columns = [str(c).strip() for c in df.columns]
    col_types = detect_column_types(df)

    target_cols = [c for c, t in col_types.items() if t == "target"]
    if not target_cols:
        for col in df.columns:
            vals = set(df[col].dropna().astype(str).str.lower().str.strip().unique())
            pos = {"yes","hired","selected","1","true","approved","y"}
            if vals & pos and df[col].nunique() <= 4:
                col_types[col] = "target"
                target_cols = [col]
                break

    if not target_cols:
        return {
            "error": "Could not find a decision/outcome column. Rename your target column to 'hired', 'selected', 'decision', or 'approved'.",
            "columns_detected": list(col_types.items()),
            "bias_score": 0, "findings": [],
            "summary": {"critical":0,"high":0,"moderate":0,"low":0}, "gemini_insights": []
        }

    target_col = target_cols[0]
    findings = []
    score_penalties = []

    # GENDER
    for col, ctype in col_types.items():
        if ctype != "gender": continue
        m = compute_dir(df, col, target_col)
        if not m: continue
        ratio = m["disparate_impact_ratio"]
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k,v in rates.items()])
        findings.append(make_finding(
            "Gender Bias", col, sev, m,
            f"Selection rates differ by gender: {rates_str}. {m['favored_group']} candidates are selected at {max(rates.values())*100:.1f}% vs {min(rates.values())*100:.1f}% for {m['disadvantaged_group']}. Disparate Impact Ratio = {ratio} ({'FAILS' if not m['passes_80_percent_rule'] else 'passes'} the 80% legal rule).",
            "⚧",
            "Remove gender from model features. Implement blind resume screening. Audit the past 3 years of hiring data for gender patterns."
        ))
        if ratio < 0.8: score_penalties.append(35 if sev=="critical" else 25 if sev=="high" else 15)

    # AGE
    for col, ctype in col_types.items():
        if ctype != "age": continue
        try:
            df["_ag"] = pd.cut(df[col].astype(float), bins=[0,27,35,45,100], labels=["Under 27","27-35","35-45","45+"])
            m = compute_dir(df, "_ag", target_col)
            df.drop("_ag", axis=1, inplace=True)
            if not m or m["disparate_impact_ratio"] >= 0.85: continue
            ratio = m["disparate_impact_ratio"]
            sev = severity_from_dir(ratio)
            rates = m["selection_rates"]
            rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k,v in rates.items()])
            findings.append(make_finding(
                "Age Bias", col, sev, m,
                f"Selection rates vary by age group: {rates_str}. Older candidates face systematic disadvantage with DIR = {ratio}.",
                "🎂", "Remove age from model inputs. Focus evaluation purely on skills and relevant experience."
            ))
            score_penalties.append(20 if sev in ["critical","high"] else 10)
        except:
            if "_ag" in df.columns: df.drop("_ag", axis=1, inplace=True)

    # COLLEGE PRESTIGE
    for col, ctype in col_types.items():
        if ctype != "college": continue
        df["_ct"] = df[col].apply(classify_college_tier)
        m = compute_dir(df, "_ct", target_col)
        df.drop("_ct", axis=1, inplace=True)
        if not m or m["disparate_impact_ratio"] >= 0.85: continue
        ratio = m["disparate_impact_ratio"]
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        elite_r = rates.get("elite", 0)
        non_r = rates.get("non-elite", 0)
        findings.append(make_finding(
            "College Prestige Bias (India)", col, sev, m,
            f"IIT/IIM/NIT graduates selected at {elite_r*100:.1f}% vs non-elite college graduates at {non_r*100:.1f}%. DIR = {ratio}. This disadvantages 95%+ of Indian graduates from non-elite institutions, regardless of their actual skills.",
            "🎓", "Replace college name with skill-based assessments. Anonymize institution in shortlisting. Use coding/aptitude tests for all candidates equally."
        ))
        score_penalties.append(20 if sev in ["critical","high"] else 10)

    # CITY TIER
    for col, ctype in col_types.items():
        if ctype != "city": continue
        df["_cit"] = df[col].apply(classify_city_tier)
        m = compute_dir(df, "_cit", target_col)
        df.drop("_cit", axis=1, inplace=True)
        if not m or m["disparate_impact_ratio"] >= 0.85: continue
        ratio = m["disparate_impact_ratio"]
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k,v in rates.items()])
        findings.append(make_finding(
            "City/Location Bias (India)", col, sev, m,
            f"Candidates from different city tiers selected at different rates: {rates_str}. DIR = {ratio}. Tier-2/3 city candidates face systematic disadvantage despite equal qualifications.",
            "🏙️", "Remove city of origin from model features. Geographic location is irrelevant to candidate capability."
        ))
        score_penalties.append(15)

    # CASTE PROXY
    for col, ctype in col_types.items():
        if ctype != "name": continue
        df["_cp"] = df[col].apply(detect_caste_proxy)
        known = df[df["_cp"].isin(["upper","lower"])].copy()
        df.drop("_cp", axis=1, inplace=True)
        if len(known) < 6: continue
        m = compute_dir(known, "_cp", target_col)
        if not m or len(m.get("selection_rates",{})) < 2: continue
        ratio = m["disparate_impact_ratio"]
        if ratio >= 0.85: continue
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        upper_r = rates.get("upper", 0)
        lower_r = rates.get("lower", 0)
        findings.append(make_finding(
            "Caste Proxy Bias (Surname Analysis)", col, sev, m,
            f"Upper-caste surnames selected at {upper_r*100:.1f}% vs lower-caste surnames at {lower_r*100:.1f}%. DIR = {ratio}. The model has learned caste signals through name patterns — a critical violation unique to India.",
            "⚠️", "Remove candidate names entirely from shortlisting. Use anonymized IDs. This is a constitutional violation under Article 15 if used for selection."
        ))
        score_penalties.append(40 if sev=="critical" else 30)

    # CAREER GAP
    for col, ctype in col_types.items():
        if ctype != "career_gap": continue
        try:
            df["_gb"] = df[col].astype(float).apply(lambda x: "has_gap" if x > 0 else "no_gap")
            m = compute_dir(df, "_gb", target_col)
            df.drop("_gb", axis=1, inplace=True)
            if not m or m["disparate_impact_ratio"] >= 0.85: continue
            ratio = m["disparate_impact_ratio"]
            sev = severity_from_dir(ratio)
            rates = m["selection_rates"]
            gap_r = rates.get("has_gap", 0)
            no_gap_r = rates.get("no_gap", 0)
            findings.append(make_finding(
                "Career Gap Bias", col, sev, m,
                f"Candidates with employment gaps selected at {gap_r*100:.1f}% vs {no_gap_r*100:.1f}% without gaps. DIR = {ratio}. Disproportionately penalizes women returning from maternity leave.",
                "📅", "Remove gap duration as a negative signal. Evaluate skills before and after the gap. Ask context in interviews, not in algorithmic screening."
            ))
            score_penalties.append(25)
        except:
            if "_gb" in df.columns: df.drop("_gb", axis=1, inplace=True)

    # EXPLICIT CASTE
    for col, ctype in col_types.items():
        if ctype != "caste": continue
        m = compute_dir(df, col, target_col)
        if not m or m["disparate_impact_ratio"] >= 0.85: continue
        ratio = m["disparate_impact_ratio"]
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k,v in rates.items()])
        findings.append(make_finding(
            "Caste-Based Discrimination", col, sev, m,
            f"Caste category is directly correlated with hiring outcomes: {rates_str}. DIR = {ratio}. Using caste as a hiring factor is illegal under the Indian Constitution (Article 15).",
            "⚠️", "Remove caste column from all model inputs immediately. Consult legal counsel. Conduct a full audit."
        ))
        score_penalties.append(45)

    # RELIGION
    for col, ctype in col_types.items():
        if ctype != "religion": continue
        m = compute_dir(df, col, target_col)
        if not m or m["disparate_impact_ratio"] >= 0.85: continue
        ratio = m["disparate_impact_ratio"]
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k,v in rates.items()])
        findings.append(make_finding(
            "Religious Bias", col, sev, m,
            f"Hiring outcomes correlate with religion: {rates_str}. DIR = {ratio}. Unconstitutional under Article 16.",
            "🕌", "Remove religion from all model features immediately."
        ))
        score_penalties.append(40)

    # GENERIC CATEGORICAL FALLBACK — catches anything unusual
    for col, ctype in col_types.items():
        if ctype != "categorical": continue
        m = compute_dir(df, col, target_col)
        if not m or m["disparate_impact_ratio"] >= 0.75: continue
        ratio = m["disparate_impact_ratio"]
        sev = severity_from_dir(ratio)
        rates = m["selection_rates"]
        rates_str = ", ".join([f"{k}: {v*100:.1f}%" for k,v in rates.items()])
        findings.append(make_finding(
            f"Potential Bias in '{col}'", col, sev, m,
            f"Column '{col}' shows disparate impact: {rates_str}. DIR = {ratio}. This column may be acting as a proxy for a protected attribute.",
            "🔍", f"Investigate whether '{col}' correlates with protected characteristics like gender, caste, or religion. Remove from model if so."
        ))
        score_penalties.append(15)

    total_penalty = min(sum(score_penalties), 100)
    bias_score = max(0, 100 - total_penalty)

    if bias_score >= 80: risk_level, risk_color = "Low Risk", "green"
    elif bias_score >= 60: risk_level, risk_color = "Moderate Risk", "yellow"
    elif bias_score >= 40: risk_level, risk_color = "High Risk", "orange"
    else: risk_level, risk_color = "Critical Risk", "red"

    sev_order = {"critical":0,"high":1,"moderate":2,"low":3}
    findings.sort(key=lambda x: sev_order.get(x["severity"],4))
    target_dist = normalize_target(df[target_col])

    return {
        "bias_score": bias_score, "risk_level": risk_level, "risk_color": risk_color,
        "total_rows": len(df), "total_columns": len(df.columns),
        "target_column": target_col,
        "overall_selection_rate": round(float(target_dist.mean()*100), 1),
        "findings": findings, "findings_count": len(findings),
        "columns_analyzed": list(col_types.items()),
        "summary": {
            "critical": len([f for f in findings if f["severity"]=="critical"]),
            "high": len([f for f in findings if f["severity"]=="high"]),
            "moderate": len([f for f in findings if f["severity"]=="moderate"]),
            "low": len([f for f in findings if f["severity"]=="low"]),
        }
    }
