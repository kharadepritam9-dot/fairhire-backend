from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import json
import os
import google.generativeai as genai
from analysis import run_full_analysis

app = FastAPI(title="FairHire India API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


@app.get("/")
def root():
    return {"status": "FairHire India API running", "gemini": bool(GEMINI_API_KEY)}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files supported.")
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {str(e)}")
    if df.shape[0] < 5:
        raise HTTPException(status_code=400, detail="Dataset too small. Need at least 5 rows.")

    result = run_full_analysis(df)
    result["gemini_insights"] = generate_gemini_insights(result)
    return result


def generate_gemini_insights(result: dict) -> list:
    findings = result.get("findings", [])
    if not findings or not GEMINI_API_KEY:
        return build_fallback_insights(findings)

    top = findings[:3]
    findings_text = "\n".join([
        f"- {f['attribute']} (column: '{f['column']}'): {f['description']} Severity: {f['severity'].upper()}. Recommendation: {f['recommendation']}"
        for f in top
    ])

    prompt = f"""You are a senior AI fairness consultant advising an HR director at an Indian company.

The following bias issues were detected in their hiring dataset:

{findings_text}

Dataset stats: {result['total_rows']} candidates analyzed, {result['overall_selection_rate']}% overall selection rate, Fairness Score: {result['bias_score']}/100.

For each finding provide a response with these exact keys:
- "finding": the attribute name
- "explanation": 2-3 sentences explaining what this means in plain English, why it happens, and why it is harmful. Be direct and specific to India's context.
- "impact": 1-2 sentences on the real-world impact on actual people in India (be specific - mention career damage, economic harm, constitutional rights).
- "fixes": array of exactly 2 specific, actionable fix steps an HR team can implement this quarter.

Return ONLY a valid JSON array. No markdown, no code blocks, no preamble."""

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        text = response.text.strip()
        # Strip markdown if present
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        return build_fallback_insights(top)
    except Exception as e:
        print(f"Gemini error: {e}")
        return build_fallback_insights(top)


def build_fallback_insights(findings: list) -> list:
    fallback_map = {
        "Gender Bias": {
            "explanation": "Your hiring data shows men and women are selected at significantly different rates. This means your historical hiring decisions, which the model learned from, contained gender bias that is now being replicated automatically at scale.",
            "impact": "Female candidates with equal or better qualifications are being rejected systematically. This directly reduces women's economic opportunities and violates the spirit of equal opportunity employment.",
            "fixes": ["Implement blind resume screening by removing gender indicators (name, pronouns, photos) before algorithmic evaluation.", "Retrain your model using a gender-balanced dataset and add a fairness constraint that enforces selection rate parity within 80%."]
        },
        "Caste Proxy Bias (Surname Analysis)": {
            "explanation": "Your model has learned to associate certain surnames with hiring outcomes, effectively using names as a proxy for caste. Even without an explicit caste field, the algorithm is discriminating based on caste identity inferred from names.",
            "impact": "Candidates from SC/ST/OBC communities are being systematically rejected regardless of their qualifications. This perpetuates generational economic inequality and is a potential violation of Article 15 of the Indian Constitution.",
            "fixes": ["Remove candidate names entirely from the shortlisting algorithm and replace with anonymous ID numbers.", "Conduct a mandatory retrospective audit of the last 2 years of hiring decisions, filtering by surname caste classification to measure historical damage."]
        },
        "College Prestige Bias (India)": {
            "explanation": "Your model is heavily rewarding IIT/IIM/NIT graduates and penalizing candidates from non-elite institutions, even when their skills and experience are comparable. The college brand is acting as a shortcut that the algorithm over-relies on.",
            "impact": "Over 95% of Indian engineering and MBA graduates study at non-elite institutions. This bias excludes a vast talent pool and concentrates opportunity among already-privileged candidates who had access to elite college coaching.",
            "fixes": ["Replace institution name with standardized skill assessment scores in your screening pipeline.", "Add a rule that no candidate can be rejected solely based on college tier without a skills test being administered."]
        },
        "Career Gap Bias": {
            "explanation": "Candidates with gaps in their employment history are being selected at much lower rates. The model treats any gap as a negative signal, without understanding context.",
            "impact": "This disproportionately harms women who took maternity or childcare leave, as well as candidates who faced economic hardship or health issues. It systematically excludes people who have already overcome significant challenges.",
            "fixes": ["Remove raw gap duration as a model feature. Replace with a binary 'gap explained' flag that is set to positive if the candidate provided a reason.", "Add a mandatory human review step for all candidates flagged only due to career gaps, before any algorithmic rejection."]
        },
        "City/Location Bias (India)": {
            "explanation": "Candidates from Tier-2 and Tier-3 cities are being selected at lower rates than those from metros. The model has learned that city of origin correlates with hiring outcomes from historical data.",
            "impact": "This perpetuates geographic inequality in India, concentrating white-collar employment in metro areas and disadvantaging talented candidates from smaller cities who have equal or greater potential.",
            "fixes": ["Remove city of origin completely from model features. Location is irrelevant to job performance unless the role requires local presence.", "Standardize your evaluation to use only skill scores, work samples, and structured interview ratings."]
        },
        "Age Bias": {
            "explanation": "Candidates in older age brackets are being selected at significantly lower rates. The model has learned that age negatively predicts hiring success based on historical bias in past decisions.",
            "impact": "Experienced candidates over 35-40 are systematically excluded, wasting accumulated expertise and violating equal opportunity principles. This also disproportionately affects women who re-enter the workforce after family responsibilities.",
            "fixes": ["Remove age and date-of-birth from all model inputs.", "Focus evaluation criteria strictly on demonstrated skills, relevant experience quality, and structured competency assessments."]
        },
    }

    results = []
    for f in findings:
        attr = f["attribute"]
        fb = fallback_map.get(attr)
        if not fb:
            fb = {
                "explanation": f["description"],
                "impact": "Candidates from disadvantaged groups face systematic rejection regardless of their actual capabilities.",
                "fixes": [f["recommendation"], "Conduct a full fairness audit of your historical hiring data with a certified AI ethics consultant."]
            }
        results.append({
            "finding": attr,
            "explanation": fb["explanation"],
            "impact": fb["impact"],
            "fixes": fb["fixes"]
        })
    return results
