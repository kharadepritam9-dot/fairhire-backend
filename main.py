from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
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
genai.configure(api_key=GEMINI_API_KEY)

@app.get("/")
def root():
    return {"status": "FairHire India API is running"}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {str(e)}")

    if df.shape[0] < 10:
        raise HTTPException(status_code=400, detail="Dataset too small. Need at least 10 rows.")

    result = run_full_analysis(df)

    # Generate Gemini explanation for top findings
    gemini_insights = generate_gemini_insights(result)
    result["gemini_insights"] = gemini_insights

    return result


def generate_gemini_insights(analysis_result: dict) -> list:
    if not GEMINI_API_KEY:
        return []

    findings = analysis_result.get("findings", [])
    if not findings:
        return []

    top_findings = findings[:3]
    findings_text = "\n".join([
        f"- {f['attribute']}: {f['description']} (Severity: {f['severity']})"
        for f in top_findings
    ])

    prompt = f"""You are a senior AI fairness consultant advising an Indian HR director.
    
The following bias issues were found in a hiring dataset:

{findings_text}

For each finding, provide:
1. A plain-English explanation of what this means and why it's harmful
2. The real-world impact on candidates in India
3. Two specific, actionable steps to fix it

Be direct, concise, and practical. Write in 2-3 sentences per finding. 
Format as JSON array with objects having keys: "finding", "explanation", "impact", "fixes" (array of 2 strings).
Return ONLY valid JSON, no markdown."""

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text)
    except Exception as e:
        return [{"finding": f["attribute"], "explanation": f["description"],
                 "impact": "Affects candidate selection fairness.",
                 "fixes": ["Review and audit training data", "Remove or anonymize protected attributes"]}
                for f in top_findings]
