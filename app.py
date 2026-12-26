import html
import json
import os
import re
import sqlite3
import time
from datetime import date
from typing import Callable, Optional

import requests
import streamlit as st
from google import genai
from google.genai import types

DB_PATH = "physio_icf_soap.db"

# Published MCID cutoffs: (threshold, direction: "up" or "down", label)
MCID_RULES = {
    "bbs": (4.0, "up", "Berg Balance Scale (pts)"),
    "tug": (2.9, "down", "Timed Up & Go (sec)"),
    "nprs": (2.0, "down", "Pain NPRS (pts)"),
    "mwt10": (0.14, "up", "10-Meter Walk Test (m/s)"),
}

PREFERRED_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-helium",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

EXCLUDED_MODEL_KEYWORDS = (
    "image",
    "tts",
    "live",
    "audio",
    "transcribe",
    "embed",
    "omni",
    "veo",
    "lyria",
    "imagen",
    "deep-research",
    "computer-use",
    "robotics",
    "aqa",
)

QUALIFIER_LABELS = {
    "0": ("None", "#dcfce7", "#166534"),
    "1": ("Mild", "#fef9c3", "#854d0e"),
    "2": ("Moderate", "#ffedd5", "#9a3412"),
    "3": ("Severe", "#fee2e2", "#991b1b"),
    "4": ("Complete", "#fecaca", "#7f1d1d"),
}

SAMPLE_CASES = {
    "Neuro: Post-Stroke Hemiparesis": {
        "notes": (
            "58yo male, 6 weeks post left MCA ischemic stroke. Rt side weakness. "
            "Lives in 2nd floor flat without lift, stays with supportive wife. "
            "Retired bank manager, wants to return to morning walks with friends and drive again. "
            "C/o stiffness in Rt hand and catching toe while walking. "
            "O/E: Rt UL MAS 1+ elbow/wrist flexors, Brunnstrom stage 3 UL, stage 4 LL. "
            "Rt ankle dorsiflexion 2/5, hip abductors 3/5. BBS 34/56, TUG 18.5s, 10MWT 0.55 m/s. "
            "Walks 10m with quad cane and SBA, Rt circumduction gait. Light touch intact. "
            "Mild fear of falling on stairs."
        ),
        "bbs": 34.0,
        "tug": 18.5,
        "nprs": 0.0,
        "mwt10": 0.55,
    },
    "Ortho: Post-Op Total Knee Arthroplasty": {
        "notes": (
            "66yo female, 3 weeks post right TKA for grade IV OA. Lives with son on ground floor, "
            "uses western toilet with grab bars. Wants to sit cross-legged for prayers and resume "
            "grocery shopping. C/o anterior knee tightness and aching pain 5/10 on stairs. "
            "O/E: Rt knee AROM 10-85 deg, mild effusion, quad lag 10 deg, quadriceps 3+/5. "
            "Walks 30m with walker independently, antalgic gait. TUG 19.0s, 10MWT 0.62 m/s, BBS 40/56."
        ),
        "bbs": 40.0,
        "tug": 19.0,
        "nprs": 5.0,
        "mwt10": 0.62,
    },
    "MSK: Chronic Low Back Pain": {
        "notes": (
            "34yo male software engineer, 4-month history of central LBP radiating to left gluteal fold, "
            "NPRS 6/10 after sitting >30 mins. No bowel/bladder issues or saddle anesthesia. "
            "Works 9 hrs/day at home desk, poor lumbar support. Unable to play weekend badminton. "
            "O/E: Lumbar flexion 50% limited with pain, extension relieves slightly. Left SLR 65 deg "
            "tight hamstrings, myotomes & reflexes intact. Deep core endurance weak (plank 15 sec)."
        ),
        "bbs": 56.0,
        "tug": 7.5,
        "nprs": 6.0,
        "mwt10": 1.30,
    },
}


# --- Strict JSON Schemas ---
EXTRACTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "demographics": {"type": "string"},
        "health_condition": {"type": "string"},
        "subjective_complaints": {"type": "array", "items": {"type": "string"}},
        "objective_findings": {"type": "array", "items": {"type": "string"}},
        "functional_status": {"type": "array", "items": {"type": "string"}},
        "contextual_factors": {"type": "array", "items": {"type": "string"}},
        "potential_red_flags": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "demographics",
        "health_condition",
        "subjective_complaints",
        "objective_findings",
        "functional_status",
        "contextual_factors",
        "potential_red_flags",
    ],
}

ICF_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "code": {"type": "string"},
        "qualifier": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["code", "qualifier", "description"],
}

MAPPER_SCHEMA = {
    "type": "object",
    "properties": {
        "icf": {
            "type": "object",
            "properties": {
                "health_condition": {"type": "string"},
                "body_functions_structures": {"type": "array", "items": ICF_ITEM_SCHEMA},
                "activity_limitations": {"type": "array", "items": ICF_ITEM_SCHEMA},
                "participation_restrictions": {"type": "array", "items": ICF_ITEM_SCHEMA},
                "environmental_facilitators": {"type": "array", "items": {"type": "string"}},
                "environmental_barriers": {"type": "array", "items": {"type": "string"}},
                "personal_factors": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "health_condition",
                "body_functions_structures",
                "activity_limitations",
                "participation_restrictions",
                "environmental_facilitators",
                "environmental_barriers",
                "personal_factors",
            ],
        },
        "soap": {
            "type": "object",
            "properties": {
                "subjective": {"type": "string"},
                "objective": {"type": "string"},
                "assessment": {"type": "string"},
                "plan": {"type": "string"},
            },
            "required": ["subjective", "objective", "assessment", "plan"],
        },
        "smart_goals": {
            "type": "object",
            "properties": {
                "short_term": {"type": "array", "items": {"type": "string"}},
                "long_term": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["short_term", "long_term"],
        },
        "red_flag_alerts": {"type": "array", "items": {"type": "string"}},
        "missing_details_to_document": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "icf",
        "soap",
        "smart_goals",
        "red_flag_alerts",
        "missing_details_to_document",
    ],
}

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "accuracy_score": {"type": "integer"},
        "hallucinations_found": {"type": "array", "items": {"type": "string"}},
        "icf_classification_warnings": {"type": "array", "items": {"type": "string"}},
        "safety_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "accuracy_score",
        "hallucinations_found",
        "icf_classification_warnings",
        "safety_notes",
    ],
}

COMBINED_SCHEMA = {
    "type": "object",
    "properties": {
        "extracted": EXTRACTOR_SCHEMA,
        "mapped": MAPPER_SCHEMA,
        "audit": AUDIT_SCHEMA,
    },
    "required": ["extracted", "mapped", "audit"],
}

GRADER_SCHEMA = {
    "type": "object",
    "properties": {
        "score_out_of_10": {"type": "integer"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "misclassifications": {"type": "array", "items": {"type": "string"}},
        "missed_key_items": {"type": "array", "items": {"type": "string"}},
        "feedback_summary": {"type": "string"},
    },
    "required": [
        "score_out_of_10",
        "strengths",
        "misclassifications",
        "missed_key_items",
        "feedback_summary",
    ],
}


# --- Helpers ---
def get_default_gemini_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"])
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


@st.cache_data(ttl=300, show_spinner=False)
def get_available_gemini_models(api_key: str) -> list[str]:
    if not api_key or not api_key.strip():
        return PREFERRED_GEMINI_MODELS
    try:
        client = genai.Client(api_key=api_key.strip())
        live_names = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            if not name:
                continue
            low = name.lower()
            if not (low.startswith("gemini") or low.startswith("gemma")):
                continue
            if any(bad in low for bad in EXCLUDED_MODEL_KEYWORDS):
                continue
            live_names.append(name)

        if not live_names:
            return PREFERRED_GEMINI_MODELS

        ordered = [m for m in PREFERRED_GEMINI_MODELS if m in live_names]
        for m in live_names:
            if m not in ordered:
                ordered.append(m)
        return ordered
    except Exception:
        return PREFERRED_GEMINI_MODELS


def parse_json_safely(raw_text: Optional[str]) -> dict:
    if not raw_text:
        raise ValueError("Model returned an empty response.")
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS visits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                visit_date TEXT NOT NULL,
                raw_notes TEXT,
                bbs REAL,
                tug REAL,
                nprs REAL,
                mwt10 REAL,
                result_json TEXT
            )
            """
        )


def save_visit(patient_id, visit_date, raw_notes, scores, result_dict):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO visits (patient_id, visit_date, raw_notes, bbs, tug, nprs, mwt10, result_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id.strip().upper(),
                str(visit_date),
                raw_notes,
                scores["bbs"],
                scores["tug"],
                scores["nprs"],
                scores["mwt10"],
                json.dumps(result_dict),
            ),
        )


def get_patient_visits(patient_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM visits WHERE patient_id = ? ORDER BY visit_date ASC, id ASC",
            (patient_id.strip().upper(),),
        ).fetchall()
    return [dict(r) for r in rows]


def _gemini_generate_with_fallback(
    client: genai.Client,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
) -> dict:
    attempts = ["prompt_json"] if model.lower().startswith("gemma") else [
        "json_schema",
        "response_schema",
        "prompt_json",
    ]
    last_err = None
    for strategy in attempts:
        for retry in range(2):
            try:
                if strategy == "json_schema":
                    cfg_kwargs = {
                        "system_instruction": system_prompt,
                        "response_mime_type": "application/json",
                        "response_json_schema": schema,
                    }
                    if "helium" not in model.lower():
                        cfg_kwargs["temperature"] = 0.2
                    resp = client.models.generate_content(
                        model=model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                elif strategy == "response_schema":
                    resp = client.models.generate_content(
                        model=model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                            response_schema=schema,
                        ),
                    )
                else:
                    prompt_with_schema = (
                        f"{system_prompt}\n\n"
                        f"Respond ONLY with valid JSON strictly matching this schema:\n"
                        f"{json.dumps(schema)}\n\n"
                        f"INPUT:\n{user_prompt}"
                    )
                    resp = client.models.generate_content(
                        model=model,
                        contents=prompt_with_schema,
                    )
                return parse_json_safely(resp.text)

            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and retry == 0:
                    time.sleep(5)
                    continue
                if any(
                    code in err_str
                    for code in ("401", "403", "404", "API_KEY_INVALID", "NOT_FOUND")
                ):
                    raise
                break

    raise RuntimeError(f"Gemini call failed for model '{model}': {last_err}")


def call_llm_json(
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema: dict,
    api_key: str = "",
    ollama_url: str = "http://localhost:11434",
) -> dict:
    if provider == "Gemini API":
        if not api_key or not api_key.strip():
            raise ValueError("Please paste your Gemini API key in the left sidebar first.")
        client = genai.Client(api_key=api_key.strip())
        return _gemini_generate_with_fallback(client, model, system_prompt, user_prompt, schema)

    payload = {
        "model": model,
        "format": schema,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {"temperature": 0.2, "num_ctx": 8192},
    }
    resp = requests.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=180)
    resp.raise_for_status()
    return parse_json_safely(resp.json()["message"]["content"])


def run_pipeline(
    provider: str,
    model: str,
    raw_notes: str,
    pipeline_mode: str,
    api_key: str = "",
    ollama_url: str = "http://localhost:11434",
    on_step: Optional[Callable[[str], None]] = None,
) -> dict:
    if pipeline_mode == "Fast 1-Call (Free-Tier Friendly)":
        if on_step:
            on_step("Running 3-stage Extract -> Map -> Audit in 1 request...")
        combined_sys = (
            "You are a senior neurology and musculoskeletal physiotherapy documentation system.\n"
            "Execute three internal stages strictly grounded in the RAW NOTES (never invent numbers or diagnoses):\n"
            "1. extracted: Extract demographics, health_condition, subjective_complaints, objective_findings, "
            "functional_status, contextual_factors, and potential_red_flags.\n"
            "2. mapped: Generate WHO ICF documentation with alphanumeric codes (e.g., b7351, d4500, d920) "
            "and severity qualifiers (.0 none, .1 mild, .2 moderate, .3 severe, .4 complete); a concise clinical SOAP note; "
            "2-3 measurable short-term (2-4 wk) and long-term (6-12 wk) SMART goals; "
            "red_flag_alerts (empty list if none); and missing_details_to_document.\n"
            "3. audit: Strictly cross-check 'mapped' against the RAW NOTES. Give an accuracy_score (1-10) "
            "and list any hallucinations_found, icf_classification_warnings, and safety_notes."
        )
        return call_llm_json(
            provider=provider,
            model=model,
            system_prompt=combined_sys,
            user_prompt=f"RAW CLINICAL NOTES:\n{raw_notes}",
            schema=COMBINED_SCHEMA,
            api_key=api_key,
            ollama_url=ollama_url,
        )

    if on_step:
        on_step("Agent 1/3 — Extracting clinical facts...")
    extractor_sys = (
        "You are a physiotherapy clinical data extractor. Extract ONLY facts explicitly "
        "present in the notes. Do not invent measurements or diagnoses. Fill all schema fields."
    )
    extracted = call_llm_json(
        provider=provider,
        model=model,
        system_prompt=extractor_sys,
        user_prompt=raw_notes,
        schema=EXTRACTOR_SCHEMA,
        api_key=api_key,
        ollama_url=ollama_url,
    )

    if on_step:
        on_step("Agent 2/3 — Mapping WHO ICF codes, SOAP note & SMART goals...")
    mapper_sys = (
        "You are a senior neurology and musculoskeletal physiotherapist. Using ONLY the extracted facts, "
        "generate structured clinical documentation matching the required JSON schema.\n"
        "- For ICF items, use valid WHO ICF alphanumeric codes (e.g., b7351, d4500, d920) and severity "
        "qualifiers (.0 none, .1 mild, .2 moderate, .3 severe, .4 complete).\n"
        "- Write clear, concise paragraphs for Subjective, Objective, Assessment, and Plan.\n"
        "- Generate 2-3 specific, measurable short-term goals (2-4 weeks) and long-term goals (6-12 weeks).\n"
        "- List any clinical red flags or safety precautions in red_flag_alerts, or return an empty list."
    )
    mapped = call_llm_json(
        provider=provider,
        model=model,
        system_prompt=mapper_sys,
        user_prompt=f"Extracted Clinical Facts:\n{json.dumps(extracted, indent=2)}",
        schema=MAPPER_SCHEMA,
        api_key=api_key,
        ollama_url=ollama_url,
    )

    if on_step:
        on_step("Agent 3/3 — Auditing for hallucinations & red flags...")
    auditor_sys = (
        "You are a clinical documentation auditor. Compare the RAW NOTES against the GENERATED OUTPUT. "
        "Give an accuracy_score from 1 to 10. List any hallucinated numbers or unsupported diagnoses in "
        "hallucinations_found, any misclassified ICF domains in icf_classification_warnings, and any "
        "missed safety considerations in safety_notes."
    )
    audit = call_llm_json(
        provider=provider,
        model=model,
        system_prompt=auditor_sys,
        user_prompt=f"RAW NOTES:\n{raw_notes}\n\nGENERATED OUTPUT:\n{json.dumps(mapped, indent=2)}",
        schema=AUDIT_SCHEMA,
        api_key=api_key,
        ollama_url=ollama_url,
    )

    return {"extracted": extracted, "mapped": mapped, "audit": audit}


def evaluate_mcid(prev_visit: dict, curr_visit: dict) -> list:
    alerts = []
    for key, (threshold, direction, label) in MCID_RULES.items():
        prev_val, curr_val = prev_visit.get(key), curr_visit.get(key)
        if prev_val is None or curr_val is None or (prev_val == 0 and curr_val == 0):
            continue
        delta = (curr_val - prev_val) if direction == "up" else (prev_val - curr_val)
        alerts.append(
            {
                "metric": label,
                "previous": prev_val,
                "current": curr_val,
                "improvement": round(delta, 2),
                "mcid_threshold": threshold,
                "clinically_meaningful": delta >= threshold,
            }
        )
    return alerts


def format_icf_code(item: dict) -> str:
    code = str(item.get("code", "")).strip()
    qual = str(item.get("qualifier", "")).strip()
    if qual and not qual.startswith("."):
        qual = f".{qual}"
    return f"{code}{qual}"


def get_qualifier_pill(item: dict) -> str:
    qual = str(item.get("qualifier", "")).strip().lstrip(".")
    digit = qual[0] if qual and qual[0] in QUALIFIER_LABELS else None
    if not digit:
        return ""
    lbl, bg, fg = QUALIFIER_LABELS[digit]
    return f"<span class='qual-tag' style='background:{bg};color:{fg};'>{lbl}</span>"


def build_markdown_report(patient_id: str, visit_date_str: str, result: dict) -> str:
    mapped = result.get("mapped", {})
    icf = mapped.get("icf", {})
    soap = mapped.get("soap", {})
    goals = mapped.get("smart_goals", {})
    audit = result.get("audit", {})

    lines = [
        f"# Physiotherapy Clinical Documentation — {patient_id.upper()}",
        f"**Visit Date:** {visit_date_str} | **Audit Score:** {audit.get('accuracy_score', 'N/A')}/10",
        "",
        "## WHO ICF Framework",
        f"**Health Condition:** {icf.get('health_condition', '—')}",
        "",
    ]
    for title, key in [
        ("Body Functions & Structures", "body_functions_structures"),
        ("Activity Limitations", "activity_limitations"),
        ("Participation Restrictions", "participation_restrictions"),
    ]:
        lines.append(f"### {title}")
        for item in icf.get(key, []):
            lines.append(f"- `{format_icf_code(item)}` — {item.get('description', '')}")
        lines.append("")

    for title, key in [
        ("Environmental Facilitators", "environmental_facilitators"),
        ("Environmental Barriers", "environmental_barriers"),
        ("Personal Factors", "personal_factors"),
    ]:
        lines.append(f"**{title}:** " + (", ".join(icf.get(key, [])) or "None"))
    lines.extend(["", "## SOAP Note"])
    for title, key in [
        ("Subjective", "subjective"),
        ("Objective", "objective"),
        ("Assessment", "assessment"),
        ("Plan", "plan"),
    ]:
        lines.append(f"**{title}:** {soap.get(key, '—')}\n")

    lines.append("## SMART Goals")
    lines.append("### Short-Term (2–4 Weeks)")
    lines.extend(f"- {g}" for g in goals.get("short_term", []))
    lines.append("\n### Long-Term (6–12 Weeks)")
    lines.extend(f"- {g}" for g in goals.get("long_term", []))
    return "\n".join(lines)


# --- Rich HTML Card Renderers ---
def render_icf_card_html(title: str, items: list, accent: str, bg_tint: str, badge_bg: str, badge_fg: str) -> str:
    if not items:
        body_html = "<div class='muted-empty'>None documented</div>"
    else:
        rows = []
        for item in items:
            if isinstance(item, dict):
                code = html.escape(format_icf_code(item))
                desc = html.escape(str(item.get("description", "")))
                qpill = get_qualifier_pill(item)
                rows.append(
                    f"<div class='icf-item'>"
                    f"<div class='icf-item-top'>"
                    f"<span class='icf-code' style='background:{badge_bg};color:{badge_fg};'>{code}</span>"
                    f"{qpill}</div>"
                    f"<div class='icf-desc'>{desc}</div>"
                    f"</div>"
                )
            else:
                rows.append(f"<div class='icf-item'><div class='icf-desc'>{html.escape(str(item))}</div></div>")
        body_html = "".join(rows)

    return (
        f"<div class='ui-card' style='border-top:3px solid {accent};'>"
        f"<div class='ui-card-head' style='background:{bg_tint};'>"
        f"<span class='ui-card-title' style='color:{badge_fg};'>{html.escape(title)}</span>"
        f"<span class='count-chip' style='background:{badge_bg};color:{badge_fg};'>{len(items)}</span>"
        f"</div>"
        f"<div class='ui-card-body'>{body_html}</div>"
        f"</div>"
    )


def render_list_card_html(title: str, items: list, accent: str, bg_tint: str, title_color: str, numbered: bool = False) -> str:
    if not items:
        body_html = "<div class='muted-empty'>None documented</div>"
    elif numbered:
        rows = []
        for idx, text in enumerate(items, start=1):
            rows.append(
                f"<div class='num-row'>"
                f"<span class='num-badge' style='background:{bg_tint};color:{title_color};border:1px solid {accent}44;'>{idx}</span>"
                f"<span class='num-text'>{html.escape(str(text))}</span>"
                f"</div>"
            )
        body_html = "".join(rows)
    else:
        body_html = (
            "<ul class='clean-list'>"
            + "".join(f"<li>{html.escape(str(x))}</li>" for x in items)
            + "</ul>"
        )

    return (
        f"<div class='ui-card' style='border-top:3px solid {accent};'>"
        f"<div class='ui-card-head' style='background:{bg_tint};'>"
        f"<span class='ui-card-title' style='color:{title_color};'>{html.escape(title)}</span>"
        f"<span class='count-chip' style='background:#ffffff;color:{title_color};'>{len(items)}</span>"
        f"</div>"
        f"<div class='ui-card-body'>{body_html}</div>"
        f"</div>"
    )


def render_soap_card_html(letter: str, title: str, text: str, accent: str, bg_tint: str, fg: str) -> str:
    safe_body = html.escape(str(text or "—")).replace("\n", "<br>")
    return (
        f"<div class='ui-card soap-card' style='border-top:3px solid {accent};'>"
        f"<div class='ui-card-head' style='background:{bg_tint};'>"
        f"<div class='soap-title-wrap'>"
        f"<span class='soap-badge' style='background:{accent};color:#ffffff;'>{letter}</span>"
        f"<span class='ui-card-title' style='color:{fg};'>{html.escape(title)}</span>"
        f"</div>"
        f"</div>"
        f"<div class='ui-card-body soap-text'>{safe_body}</div>"
        f"</div>"
    )


def render_kpi_card_html(label: str, value: str, delta: Optional[str] = None, positive: Optional[bool] = None) -> str:
    delta_html = ""
    if delta:
        if positive is True:
            d_bg, d_fg = "#dcfce7", "#166534"
        elif positive is False:
            d_bg, d_fg = "#fee2e2", "#991b1b"
        else:
            d_bg, d_fg = "#f1f5f9", "#475569"
        delta_html = f"<span class='kpi-delta' style='background:{d_bg};color:{d_fg};'>{html.escape(delta)}</span>"
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-val-row'><span class='kpi-val'>{html.escape(value)}</span>{delta_html}</div>"
        f"</div>"
    )


# --- Page Config & Modern Soft-Pastel Clinical CSS ---
st.set_page_config(
    page_title="ICF & SOAP Clinical Mapper Pro",
    layout="wide",
    initial_sidebar_state="collapsed",
)
init_db()

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #f6f8fb;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    .stDeployButton, footer, #MainMenu {
        display: none !important;
    }
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1460px;
    }

    /* Top Hero Header */
    .hero-bar {
        background: linear-gradient(135deg, #ffffff 0%, #f0fdfa 100%);
        border: 1px solid #dbe7e5;
        border-radius: 14px;
        padding: 0.85rem 1.25rem;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .hero-left {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .hero-logo {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.95rem;
        box-shadow: 0 4px 10px rgba(13, 148, 136, 0.22);
        flex-shrink: 0;
    }
    .hero-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.82rem;
        color: #64748b;
        margin-top: 0.1rem;
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        font-size: 0.78rem;
        font-weight: 600;
        color: #334155;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        display: inline-block;
    }

    /* Pill-style Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: #eef2f7;
        padding: 0.28rem;
        border-radius: 11px;
        border: 1px solid #e2e8f0;
        width: fit-content;
        margin-bottom: 0.55rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.38rem 0.95rem;
        font-size: 0.84rem;
        font-weight: 600;
        color: #475569;
        border: none !important;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: #0f766e !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Primary Button Polish */
    button[kind="primary"] {
        background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%) !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        padding: 0.52rem 1rem !important;
        box-shadow: 0 3px 10px rgba(13, 148, 136, 0.22) !important;
        transition: transform 0.12s ease, box-shadow 0.12s ease !important;
    }
    button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(13, 148, 136, 0.3) !important;
    }
    button[kind="secondary"] {
        border-radius: 9px !important;
        border: 1px solid #cbd5e1 !important;
        background: #ffffff !important;
        font-weight: 600 !important;
        color: #334155 !important;
    }

    /* Input Container Card */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-radius: 14px !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }

    /* Clinical Cards */
    .ui-card {
        background: #ffffff;
        border: 1px solid #e5eaf2;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        margin-bottom: 0.7rem;
        height: 100%;
    }
    .ui-card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.52rem 0.8rem;
        border-bottom: 1px solid #edf2f7;
    }
    .ui-card-title {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.045em;
    }
    .count-chip {
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
    }
    .ui-card-body {
        padding: 0.72rem 0.85rem;
    }

    /* WHO ICF Diagram Elements */
    .hc-box {
        background: linear-gradient(135deg, #f0fdfa 0%, #e6fffa 100%);
        border: 1px solid #99f6e4;
        border-left: 4px solid #0d9488;
        border-radius: 11px;
        padding: 0.65rem 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .hc-kicker {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0f766e;
    }
    .hc-text {
        font-size: 0.93rem;
        font-weight: 600;
        color: #134e4a;
        margin-top: 0.1rem;
    }
    .flow-arrow {
        text-align: center;
        font-size: 0.75rem;
        font-weight: 600;
        color: #94a3b8;
        letter-spacing: 0.04em;
        margin: 0.25rem 0 0.35rem 0;
    }
    .icf-item {
        padding-bottom: 0.48rem;
        margin-bottom: 0.48rem;
        border-bottom: 1px dashed #eef2f7;
    }
    .icf-item:last-child {
        padding-bottom: 0;
        margin-bottom: 0;
        border-bottom: none;
    }
    .icf-item-top {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.2rem;
    }
    .icf-code {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 0.1rem 0.42rem;
        border-radius: 5px;
    }
    .qual-tag {
        font-size: 0.67rem;
        font-weight: 700;
        padding: 0.08rem 0.38rem;
        border-radius: 999px;
    }
    .icf-desc {
        font-size: 0.84rem;
        line-height: 1.42;
        color: #1e293b;
    }

    /* SOAP Cards */
    .soap-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .soap-badge {
        width: 23px;
        height: 23px;
        border-radius: 6px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .soap-text {
        font-size: 0.87rem;
        line-height: 1.58;
        color: #1e293b;
        min-height: 108px;
    }

    /* Numbered Goals & Clean Lists */
    .num-row {
        display: flex;
        align-items: flex-start;
        gap: 0.55rem;
        margin-bottom: 0.55rem;
        font-size: 0.85rem;
        line-height: 1.45;
        color: #1e293b;
    }
    .num-row:last-child { margin-bottom: 0; }
    .num-badge {
        width: 22px;
        height: 22px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.72rem;
        font-weight: 700;
        flex-shrink: 0;
        margin-top: 1px;
    }
    .clean-list {
        margin: 0;
        padding-left: 1.05rem;
        font-size: 0.84rem;
        line-height: 1.48;
        color: #1e293b;
    }
    .clean-list li { margin-bottom: 0.32rem; }
    .muted-empty {
        font-size: 0.82rem;
        color: #94a3b8;
        font-style: italic;
    }

    /* Summary Strip & Pills */
    .summary-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
        margin-bottom: 0.55rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        padding: 0.25rem 0.68rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .pill-teal { background: #ccfbf1; color: #115e59; }
    .pill-indigo { background: #e0e7ff; color: #3730a3; }
    .pill-amber { background: #fef3c7; color: #92400e; }
    .pill-red { background: #fee2e2; color: #991b1b; }
    .pill-slate { background: #eef2f7; color: #334155; }

    /* Precautions Banner */
    .alert-banner {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #dc2626;
        border-radius: 10px;
        padding: 0.58rem 0.85rem;
        margin-bottom: 0.65rem;
        font-size: 0.83rem;
        color: #991b1b;
        line-height: 1.45;
    }

    /* KPI & Progress Gauge Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e5eaf2;
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        margin-bottom: 0.65rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
    }
    .kpi-val-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        margin-top: 0.28rem;
        gap: 0.4rem;
    }
    .kpi-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f172a;
    }
    .kpi-delta {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
    }
    .gauge-track {
        width: 100%;
        height: 9px;
        border-radius: 999px;
        background: #e2e8f0;
        overflow: hidden;
        margin-top: 0.4rem;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* MCID Status Row */
    .mcid-row {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
        margin-bottom: 0.55rem;
    }
    .mcid-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.83rem;
        font-weight: 600;
        color: #1e293b;
    }
    .mcid-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.18rem;
    }

    /* Missing Details Chips */
    .chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .gap-chip {
        background: #fffbeb;
        border: 1px solid #fde68a;
        color: #92400e;
        font-size: 0.8rem;
        font-weight: 500;
        padding: 0.3rem 0.65rem;
        border-radius: 8px;
    }

    /* Empty State */
    .empty-state {
        background: #ffffff;
        border: 1.5px dashed #cbd5e1;
        border-radius: 14px;
        padding: 2.6rem 1.8rem;
        text-align: center;
        color: #64748b;
    }
    .empty-icon {
        width: 48px;
        height: 48px;
        border-radius: 12px;
        background: #f0fdfa;
        color: #0d9488;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.7rem;
    }
    .section-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #0f766e;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Session State Init ---
if "raw_notes" not in st.session_state:
    st.session_state["raw_notes"] = ""
if "bbs_val" not in st.session_state:
    st.session_state["bbs_val"] = 34.0
if "tug_val" not in st.session_state:
    st.session_state["tug_val"] = 18.5
if "nprs_val" not in st.session_state:
    st.session_state["nprs_val"] = 0.0
if "mwt10_val" not in st.session_state:
    st.session_state["mwt10_val"] = 0.55
for _k in ("stu_imp", "stu_act", "stu_par", "stu_ctx"):
    if _k not in st.session_state:
        st.session_state[_k] = ""


def load_selected_sample():
    chosen = SAMPLE_CASES[st.session_state["sample_choice"]]
    st.session_state["raw_notes"] = chosen["notes"]
    st.session_state["bbs_val"] = chosen["bbs"]
    st.session_state["tug_val"] = chosen["tug"]
    st.session_state["nprs_val"] = chosen["nprs"]
    st.session_state["mwt10_val"] = chosen["mwt10"]


def fill_sample_student_attempt():
    st.session_state["stu_imp"] = (
        "Rt UL flexor spasticity MAS 1+, Rt ankle dorsiflexion 2/5, hip abductors 3/5, "
        "impaired balance (BBS 34/56), unable to walk to park with friends."
    )
    st.session_state["stu_act"] = "Walks 10m with quad cane and SBA, circumduction gait, fear of stairs."
    st.session_state["stu_par"] = "Cannot drive again, difficulty climbing stairs."
    st.session_state["stu_ctx"] = "Lives on 2nd floor without lift, supportive wife, retired bank manager."


# --- Sidebar: AI Backend Settings ---
with st.sidebar:
    st.markdown("### AI Provider Settings")
    provider = st.radio("Backend", ["Gemini API", "Local Ollama"], index=0)

    gemini_api_key = ""
    ollama_url = "http://localhost:11434"

    if provider == "Gemini API":
        gemini_api_key = st.text_input(
            "Gemini API Key",
            value=get_default_gemini_key(),
            type="password",
            placeholder="AIzaSy...",
            help="Loaded automatically from .streamlit/secrets.toml if present.",
        )
        available_models = get_available_gemini_models(gemini_api_key)
        model_name = st.selectbox("Gemini Model", available_models, index=0)
        pipeline_mode = st.radio(
            "Execution Mode",
            ["Fast 1-Call (Free-Tier Friendly)", "Full 3-Agent Sequential (3 Calls)"],
            index=0,
            help="Fast 1-Call runs Extract, Map, and Audit in 1 request to avoid free-tier RPM limits.",
        )
        st.caption("Use synthetic/de-identified cases on the free API tier.")
    else:
        ollama_url = st.text_input("Ollama Base URL", value="http://localhost:11434")
        model_name = st.text_input("Ollama Model", value="gemma3:4b")
        pipeline_mode = st.radio(
            "Execution Mode",
            ["Full 3-Agent Sequential (3 Calls)", "Fast 1-Call (Free-Tier Friendly)"],
            index=0,
        )
        st.caption("Runs 100% locally via Ollama.")


# --- Top Hero Bar ---
st.markdown(
    f"""
    <div class="hero-bar">
        <div class="hero-left">
            <div class="hero-logo">PT</div>
            <div>
                <div class="hero-title">ICF &amp; SOAP Clinical Mapper Pro</div>
                <div class="hero-sub">Biopsychosocial WHO ICF Coding · Structured SOAP Documentation · MCID Analytics</div>
            </div>
        </div>
        <div class="status-chip">
            <span class="status-dot"></span>
            <span>{html.escape(provider)} · {html.escape(model_name)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Main Workspace Tabs ---
tab_mapper, tab_tracker, tab_grader = st.tabs(
    ["Clinical Mapper", "Longitudinal & MCID Tracker", "Student Practice Grader"]
)


# ==============================================================================
# TAB 1: CLINICAL MAPPER
# ==============================================================================
with tab_mapper:
    col_in, col_out = st.columns([0.88, 1.62], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown("<div class='section-kicker'>Patient &amp; Case Input</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            patient_id = c1.text_input("Patient ID", value="PT-001")
            visit_date = c2.date_input("Visit Date", value=date.today())

            sc1, sc2 = st.columns([2.2, 1])
            sc1.selectbox(
                "Sample Case",
                list(SAMPLE_CASES.keys()),
                key="sample_choice",
                label_visibility="collapsed",
            )
            sc2.button("Load Case", on_click=load_selected_sample, use_container_width=True)

            raw_notes = st.text_area(
                "Rough Clinical Assessment Notes",
                key="raw_notes",
                height=155,
                placeholder="Paste rough assessment notes or click Load Case above...",
            )

            st.markdown("<div class='section-kicker' style='margin-top:0.3rem;'>Outcome Measures (MCID Tracking)</div>", unsafe_allow_html=True)
            s1, s2, s3, s4 = st.columns(4)
            bbs = s1.number_input("BBS /56", 0.0, 56.0, key="bbs_val", step=1.0)
            tug = s2.number_input("TUG (s)", 0.0, 300.0, key="tug_val", step=0.5)
            nprs = s3.number_input("NPRS", 0.0, 10.0, key="nprs_val", step=1.0)
            mwt10 = s4.number_input("10MWT", 0.0, 5.0, key="mwt10_val", step=0.05)

            run_btn = st.button(
                "Generate ICF + SOAP & Save Visit",
                type="primary",
                use_container_width=True,
            )

    with col_out:
        if run_btn:
            if not raw_notes.strip():
                st.warning("Enter rough clinical notes or click Load Case first.")
            else:
                error_msg = None
                with st.status(f"Structuring clinical notes with {model_name}...", expanded=True) as status:
                    try:
                        result = run_pipeline(
                            provider=provider,
                            model=model_name,
                            raw_notes=raw_notes,
                            pipeline_mode=pipeline_mode,
                            api_key=gemini_api_key,
                            ollama_url=ollama_url,
                            on_step=lambda msg: st.write(msg),
                        )
                        save_visit(
                            patient_id,
                            visit_date,
                            raw_notes,
                            {"bbs": bbs, "tug": tug, "nprs": nprs, "mwt10": mwt10},
                            result,
                        )
                        st.session_state["last_result"] = result
                        st.session_state["last_meta"] = {
                            "patient_id": patient_id,
                            "visit_date": str(visit_date),
                        }
                        status.update(
                            label="Clinical documentation generated & visit saved.",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as e:
                        error_msg = str(e)
                        status.update(label="Pipeline failed", state="error", expanded=False)

                if error_msg:
                    st.error(f"**Pipeline Error:** {error_msg}")
                    st.info(
                        "Open the left sidebar (`>>`) to switch models or verify your API key."
                    )

        if "last_result" not in st.session_state:
            st.markdown(
                """
                <div class="empty-state">
                    <div class="empty-icon">ICF</div><br>
                    <strong style="color:#0f172a;font-size:1.05rem;">Ready to Structure Clinical Notes</strong><br><br>
                    Choose a sample Neuro, Ortho, or MSK case on the left (or paste your own notes) and click
                    <strong>Generate ICF + SOAP &amp; Save Visit</strong>.<br>
                    Your report will appear here in clean tabs: <strong>WHO ICF Diagram</strong>,
                    <strong>SOAP Note</strong>, <strong>SMART Goals</strong>, and <strong>Clinical Audit</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            result = st.session_state["last_result"]
            meta = st.session_state.get(
                "last_meta", {"patient_id": patient_id, "visit_date": str(visit_date)}
            )
            mapped = result.get("mapped", {})
            audit = result.get("audit", {})
            icf = mapped.get("icf", {})
            soap = mapped.get("soap", {})
            goals = mapped.get("smart_goals", {})
            red_flags = mapped.get("red_flag_alerts", [])
            hallucinations = audit.get("hallucinations_found", [])

            top_l, top_r = st.columns([3.3, 1])
            score = audit.get("accuracy_score", "N/A")
            score_cls = "pill-teal" if isinstance(score, int) and score >= 8 else "pill-amber"
            hall_cls = "pill-teal" if len(hallucinations) == 0 else "pill-red"
            rf_cls = "pill-red" if red_flags else "pill-slate"

            top_l.markdown(
                f"""
                <div class="summary-strip">
                    <span class="pill pill-indigo">{html.escape(meta['patient_id'].upper())} · {html.escape(meta['visit_date'])}</span>
                    <span class="pill {score_cls}">Audit Score: {score}/10</span>
                    <span class="pill {hall_cls}">Hallucinations: {len(hallucinations)}</span>
                    <span class="pill {rf_cls}">Precautions: {len(red_flags)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            md_report = build_markdown_report(meta["patient_id"], meta["visit_date"], result)
            top_r.download_button(
                "Download (.md)",
                data=md_report,
                file_name=f"{meta['patient_id'].upper()}_{meta['visit_date']}_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

            if red_flags:
                flags_html = " &nbsp;·&nbsp; ".join(html.escape(str(f)) for f in red_flags)
                st.markdown(
                    f"<div class='alert-banner'><strong>Clinical Precautions / Red Flags:</strong> {flags_html}</div>",
                    unsafe_allow_html=True,
                )

            ot_icf, ot_soap, ot_goals, ot_audit = st.tabs(
                ["WHO ICF Diagram", "SOAP Note", "SMART Goals & Gaps", "Clinical Audit"]
            )

            # OUTPUT TAB 1: BIOPSYCHOSOCIAL WHO ICF DIAGRAM
            with ot_icf:
                hc = html.escape(str(icf.get("health_condition", "Not specified")))
                st.markdown(
                    f"<div class='hc-box'><div>"
                    f"<div class='hc-kicker'>Health Condition (Disorder / Disease)</div>"
                    f"<div class='hc-text'>{hc}</div>"
                    f"</div></div>"
                    f"<div class='flow-arrow'>↓ &nbsp; Functioning &amp; Disability &nbsp; ↓</div>",
                    unsafe_allow_html=True,
                )

                r1_c1, r1_c2, r1_c3 = st.columns(3, gap="small")
                r1_c1.markdown(
                    render_icf_card_html(
                        "Body Functions & Structures",
                        icf.get("body_functions_structures", []),
                        accent="#f43f5e",
                        bg_tint="#fff1f2",
                        badge_bg="#ffe4e6",
                        badge_fg="#9f1239",
                    ),
                    unsafe_allow_html=True,
                )
                r1_c2.markdown(
                    render_icf_card_html(
                        "Activity Limitations",
                        icf.get("activity_limitations", []),
                        accent="#f59e0b",
                        bg_tint="#fffbeb",
                        badge_bg="#fef3c7",
                        badge_fg="#92400e",
                    ),
                    unsafe_allow_html=True,
                )
                r1_c3.markdown(
                    render_icf_card_html(
                        "Participation Restrictions",
                        icf.get("participation_restrictions", []),
                        accent="#6366f1",
                        bg_tint="#eef2ff",
                        badge_bg="#e0e7ff",
                        badge_fg="#3730a3",
                    ),
                    unsafe_allow_html=True,
                )

                st.markdown(
                    "<div class='flow-arrow'>↕ &nbsp; Contextual Factors &nbsp; ↕</div>",
                    unsafe_allow_html=True,
                )

                r2_c1, r2_c2, r2_c3 = st.columns(3, gap="small")
                r2_c1.markdown(
                    render_list_card_html(
                        "Env. Facilitators",
                        icf.get("environmental_facilitators", []),
                        accent="#10b981",
                        bg_tint="#ecfdf5",
                        title_color="#065f46",
                    ),
                    unsafe_allow_html=True,
                )
                r2_c2.markdown(
                    render_list_card_html(
                        "Env. Barriers",
                        icf.get("environmental_barriers", []),
                        accent="#f97316",
                        bg_tint="#fff7ed",
                        title_color="#9a3412",
                    ),
                    unsafe_allow_html=True,
                )
                r2_c3.markdown(
                    render_list_card_html(
                        "Personal Factors",
                        icf.get("personal_factors", []),
                        accent="#0ea5e9",
                        bg_tint="#f0f9ff",
                        title_color="#075985",
                    ),
                    unsafe_allow_html=True,
                )

            # OUTPUT TAB 2: 2x2 SOAP GRID
            with ot_soap:
                s_col1, s_col2 = st.columns(2, gap="small")
                s_col1.markdown(
                    render_soap_card_html("S", "Subjective", soap.get("subjective", ""), "#3b82f6", "#eff6ff", "#1d4ed8"),
                    unsafe_allow_html=True,
                )
                s_col2.markdown(
                    render_soap_card_html("O", "Objective", soap.get("objective", ""), "#10b981", "#ecfdf5", "#047857"),
                    unsafe_allow_html=True,
                )
                s_col3, s_col4 = st.columns(2, gap="small")
                s_col3.markdown(
                    render_soap_card_html("A", "Assessment", soap.get("assessment", ""), "#f59e0b", "#fffbeb", "#b45309"),
                    unsafe_allow_html=True,
                )
                s_col4.markdown(
                    render_soap_card_html("P", "Plan", soap.get("plan", ""), "#8b5cf6", "#f5f3ff", "#6d28d9"),
                    unsafe_allow_html=True,
                )

            # OUTPUT TAB 3: SMART GOALS & DOCUMENTATION GAPS
            with ot_goals:
                g_left, g_right = st.columns(2, gap="small")
                g_left.markdown(
                    render_list_card_html(
                        "Short-Term Goals (2–4 Weeks)",
                        goals.get("short_term", []),
                        accent="#0d9488",
                        bg_tint="#f0fdfa",
                        title_color="#115e59",
                        numbered=True,
                    ),
                    unsafe_allow_html=True,
                )
                g_right.markdown(
                    render_list_card_html(
                        "Long-Term Goals (6–12 Weeks)",
                        goals.get("long_term", []),
                        accent="#6366f1",
                        bg_tint="#eef2ff",
                        title_color="#3730a3",
                        numbered=True,
                    ),
                    unsafe_allow_html=True,
                )

                gaps = mapped.get("missing_details_to_document", [])
                chips = (
                    "<div class='chip-wrap'>"
                    + "".join(f"<span class='gap-chip'>+ {html.escape(str(g))}</span>" for g in gaps)
                    + "</div>"
                    if gaps
                    else "<div class='muted-empty'>No major documentation gaps detected.</div>"
                )
                st.markdown(
                    f"<div class='ui-card' style='border-top:3px solid #f59e0b;'>"
                    f"<div class='ui-card-head' style='background:#fffbeb;'>"
                    f"<span class='ui-card-title' style='color:#92400e;'>Suggested Additions / Missing Details</span>"
                    f"<span class='count-chip' style='background:#ffffff;color:#92400e;'>{len(gaps)}</span>"
                    f"</div><div class='ui-card-body'>{chips}</div></div>",
                    unsafe_allow_html=True,
                )

            # OUTPUT TAB 4: CLINICAL AUDIT & RAW JSON
            with ot_audit:
                num_score = score if isinstance(score, int) else 0
                pct = max(0, min(100, num_score * 10))
                bar_color = "#10b981" if num_score >= 8 else ("#f59e0b" if num_score >= 6 else "#ef4444")

                st.markdown(
                    f"<div class='kpi-card'>"
                    f"<div class='kpi-label'>Clinical Grounding &amp; Accuracy Gauge</div>"
                    f"<div class='kpi-val-row'><span class='kpi-val'>{score} / 10</span>"
                    f"<span class='pill {'pill-teal' if num_score >= 8 else 'pill-amber'}'>{'Verified' if num_score >= 8 else 'Review Recommended'}</span></div>"
                    f"<div class='gauge-track'><div class='gauge-fill' style='width:{pct}%;background:{bar_color};'></div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                a1, a2 = st.columns(2, gap="small")
                a1.markdown(
                    render_list_card_html(
                        "Hallucinations Flagged",
                        hallucinations,
                        accent="#ef4444" if hallucinations else "#10b981",
                        bg_tint="#fef2f2" if hallucinations else "#ecfdf5",
                        title_color="#991b1b" if hallucinations else "#065f46",
                    ),
                    unsafe_allow_html=True,
                )
                combined_notes = audit.get("icf_classification_warnings", []) + audit.get("safety_notes", [])
                a2.markdown(
                    render_list_card_html(
                        "ICF Classification & Safety Notes",
                        combined_notes,
                        accent="#f59e0b" if combined_notes else "#10b981",
                        bg_tint="#fffbeb" if combined_notes else "#ecfdf5",
                        title_color="#92400e" if combined_notes else "#065f46",
                    ),
                    unsafe_allow_html=True,
                )

                with st.expander("Inspect Raw Structured JSON"):
                    st.json(result)


# ==============================================================================
# TAB 2: LONGITUDINAL & MCID TRACKER
# ==============================================================================
with tab_tracker:
    t_top1, _ = st.columns([1, 3])
    lookup_id = t_top1.text_input("Patient ID Lookup", value="PT-001")
    visits = get_patient_visits(lookup_id)

    if not visits:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">📈</div><br>
                <strong style="color:#0f172a;font-size:1rem;">No Visit History Yet</strong><br><br>
                Save at least two visits for this Patient ID in the <strong>Clinical Mapper</strong> tab to unlock trend graphs and MCID clinical significance alerts.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        latest = visits[-1]
        prev = visits[-2] if len(visits) >= 2 else None

        k1, k2, k3, k4 = st.columns(4, gap="small")
        bbs_d = latest["bbs"] - prev["bbs"] if prev else None
        tug_d = latest["tug"] - prev["tug"] if prev else None
        nprs_d = latest["nprs"] - prev["nprs"] if prev else None
        mwt_d = latest["mwt10"] - prev["mwt10"] if prev else None

        k1.markdown(
            render_kpi_card_html(
                "Berg Balance Scale",
                f"{latest['bbs']:.1f} / 56",
                f"{bbs_d:+.1f} pts" if bbs_d is not None else "Baseline",
                positive=(bbs_d >= 0) if bbs_d is not None else None,
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            render_kpi_card_html(
                "Timed Up & Go",
                f"{latest['tug']:.1f} s",
                f"{tug_d:+.1f} s" if tug_d is not None else "Baseline",
                positive=(tug_d <= 0) if tug_d is not None else None,
            ),
            unsafe_allow_html=True,
        )
        k3.markdown(
            render_kpi_card_html(
                "Pain (NPRS)",
                f"{latest['nprs']:.1f} / 10",
                f"{nprs_d:+.1f} pts" if nprs_d is not None else "Baseline",
                positive=(nprs_d <= 0) if nprs_d is not None else None,
            ),
            unsafe_allow_html=True,
        )
        k4.markdown(
            render_kpi_card_html(
                "10-Meter Walk Test",
                f"{latest['mwt10']:.2f} m/s",
                f"{mwt_d:+.2f} m/s" if mwt_d is not None else "Baseline",
                positive=(mwt_d >= 0) if mwt_d is not None else None,
            ),
            unsafe_allow_html=True,
        )

        tr_chart, tr_log = st.tabs(["Trends & MCID Analysis", "Saved Visit History"])

        with tr_chart:
            c_left, c_right = st.columns([1.28, 1], gap="large")
            with c_left:
                with st.container(border=True):
                    st.markdown("<div class='section-kicker'>Longitudinal Outcome Trends</div>", unsafe_allow_html=True)
                    chart_data = {
                        "Visit": [f"{v['visit_date']} (#{v['id']})" for v in visits],
                        "BBS (/56)": [v["bbs"] for v in visits],
                        "TUG (sec)": [v["tug"] for v in visits],
                        "10MWT (m/s)": [v["mwt10"] for v in visits],
                    }
                    st.line_chart(chart_data, x="Visit", height=300)

            with c_right:
                with st.container(border=True):
                    st.markdown("<div class='section-kicker'>MCID Status (Latest vs. Previous Visit)</div>", unsafe_allow_html=True)
                    if len(visits) < 2:
                        st.info("Save one more visit for this Patient ID to compute MCID cutoffs.")
                    else:
                        for m in evaluate_mcid(prev, latest):
                            met = m["clinically_meaningful"]
                            pill_cls = "pill-teal" if met else "pill-amber"
                            pill_txt = "MCID Met" if met else "Below Cutoff"
                            ratio = max(0, min(100, int((m["improvement"] / m["mcid_threshold"]) * 100))) if m["mcid_threshold"] else 0
                            fill_col = "#10b981" if met else "#f59e0b"
                            st.markdown(
                                f"<div class='mcid-row'>"
                                f"<div class='mcid-top'><span>{html.escape(m['metric'])}</span>"
                                f"<span class='pill {pill_cls}'>{pill_txt}</span></div>"
                                f"<div class='mcid-sub'>{m['previous']} → <strong>{m['current']}</strong> "
                                f"(Improvement: {m['improvement']:+.2f} · Cutoff ≥ {m['mcid_threshold']})</div>"
                                f"<div class='gauge-track'><div class='gauge-fill' style='width:{ratio}%;background:{fill_col};'></div></div>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

        with tr_log:
            table_rows = [
                {
                    "Visit #": v["id"],
                    "Date": v["visit_date"],
                    "BBS": v["bbs"],
                    "TUG (s)": v["tug"],
                    "NPRS": v["nprs"],
                    "10MWT (m/s)": v["mwt10"],
                    "Notes Preview": (v["raw_notes"] or "")[:95] + "...",
                }
                for v in reversed(visits)
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 3: STUDENT PRACTICE & AUTO-GRADER
# ==============================================================================
with tab_grader:
    g_col_in, g_col_out = st.columns([1.15, 1], gap="large")

    with g_col_in:
        with st.container(border=True):
            gh1, gh2 = st.columns([2.2, 1])
            case_name = gh1.selectbox("Practice Case", list(SAMPLE_CASES.keys()), label_visibility="collapsed")
            gh2.button("Fill Sample Attempt", on_click=fill_sample_student_attempt, use_container_width=True)

            active_case_text = SAMPLE_CASES[case_name]["notes"]
            st.markdown(
                f"<div class='hc-box' style='margin-bottom:0.7rem;'><div>"
                f"<div class='hc-kicker'>Case Vignette</div>"
                f"<div style='font-size:0.84rem;color:#134e4a;line-height:1.48;margin-top:0.18rem;'>"
                f"{html.escape(active_case_text)}</div></div></div>",
                unsafe_allow_html=True,
            )

            r1_a, r1_b = st.columns(2)
            stu_imp = r1_a.text_area("Body Functions & Structures (Impairments)", key="stu_imp", height=95)
            stu_act = r1_b.text_area("Activity Limitations", key="stu_act", height=95)

            r2_a, r2_b = st.columns(2)
            stu_par = r2_a.text_area("Participation Restrictions", key="stu_par", height=95)
            stu_ctx = r2_b.text_area("Contextual Factors (Env. & Personal)", key="stu_ctx", height=95)

            grade_btn = st.button("Grade My ICF Mapping", type="primary", use_container_width=True)

    with g_col_out:
        if grade_btn:
            grader_sys = (
                "You are a physiotherapy professor grading a student's WHO ICF classification. "
                "Check whether items are placed in the correct ICF domain (e.g., flag if an impairment "
                "was placed under Activity, or an Activity under Participation). Score from 1 to 10."
            )
            student_payload = (
                f"CASE:\n{active_case_text}\n\n"
                f"STUDENT SUBMISSION:\n"
                f"- Impairments: {stu_imp}\n"
                f"- Activity Limitations: {stu_act}\n"
                f"- Participation Restrictions: {stu_par}\n"
                f"- Contextual Factors: {stu_ctx}"
            )
            with st.spinner("Evaluating clinical reasoning..."):
                try:
                    st.session_state["last_grade"] = call_llm_json(
                        provider=provider,
                        model=model_name,
                        system_prompt=grader_sys,
                        user_prompt=student_payload,
                        schema=GRADER_SCHEMA,
                        api_key=gemini_api_key,
                        ollama_url=ollama_url,
                    )
                except Exception as e:
                    st.error(f"Grading failed: {e}")

        if "last_grade" not in st.session_state:
            st.markdown(
                """
                <div class="empty-state">
                    <div class="empty-icon">🎓</div><br>
                    <strong style="color:#0f172a;font-size:1.02rem;">Rubric Feedback Panel</strong><br><br>
                    Classify the case vignette into the four ICF domains on the left (or click
                    <strong>Fill Sample Attempt</strong>) and press <strong>Grade My ICF Mapping</strong>
                    for instant domain-level feedback.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            grade = st.session_state["last_grade"]
            g_score = grade.get("score_out_of_10", 0)
            g_pct = max(0, min(100, int(g_score) * 10)) if isinstance(g_score, int) else 0
            g_col = "#10b981" if g_pct >= 80 else ("#f59e0b" if g_pct >= 60 else "#ef4444")

            st.markdown(
                f"<div class='kpi-card'>"
                f"<div class='kpi-label'>ICF Classification Rubric Score</div>"
                f"<div class='kpi-val-row'><span class='kpi-val'>{g_score} / 10</span>"
                f"<span class='pill {'pill-teal' if g_pct >= 80 else 'pill-amber'}'>"
                f"{len(grade.get('misclassifications', []))} Misclassifications · "
                f"{len(grade.get('missed_key_items', []))} Missed</span></div>"
                f"<div class='gauge-track'><div class='gauge-fill' style='width:{g_pct}%;background:{g_col};'></div></div>"
                f"<div style='font-size:0.85rem;color:#334155;margin-top:0.65rem;line-height:1.5;'>"
                f"{html.escape(str(grade.get('feedback_summary', '')))}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            gt1, gt2, gt3 = st.tabs(["Misclassifications", "Missed Items", "Strengths"])
            with gt1:
                st.markdown(
                    render_list_card_html(
                        "Domain Misclassifications",
                        grade.get("misclassifications", []),
                        accent="#ef4444",
                        bg_tint="#fef2f2",
                        title_color="#991b1b",
                    ),
                    unsafe_allow_html=True,
                )
            with gt2:
                st.markdown(
                    render_list_card_html(
                        "Missed Clinical Details",
                        grade.get("missed_key_items", []),
                        accent="#f59e0b",
                        bg_tint="#fffbeb",
                        title_color="#92400e",
                    ),
                    unsafe_allow_html=True,
                )
            with gt3:
                st.markdown(
                    render_list_card_html(
                        "Clinical Strengths",
                        grade.get("strengths", []),
                        accent="#10b981",
                        bg_tint="#ecfdf5",
                        title_color="#065f46",
                    ),
                    unsafe_allow_html=True,
                )