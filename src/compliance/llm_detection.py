import re
import json
import pandas as pd
from typing import Dict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_ = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
).eval()

def _qwen_predict_compliance(text: str, speaker: str, context_verified: bool) -> Dict[str, any]:
    try:
        sanitized_text = text.strip().replace('"', '\\"').replace('\n', ' ')
        
        prompt = f"""
            You are a strict Compliance Auditor for call transcripts.

            Rules:
            - A compliance violation occurs if the AGENT reveals sensitive information 
              (account details, balance, SSN, DOB, card numbers, address, etc.)
              BEFORE the customer has been verified.
            - Customer disclosures are NOT violations, but should be logged for monitoring.
            - Verification includes asking or confirming identity, DOB, address, or security questions.
            - Use factual, non-hallucinated outputs.
            - Output ONLY JSON.

            JSON Format:
            {{
              "violationStatus": "True or False",
              "violationReasons": ["list", "of", "reasons"]
            }}

            Speaker: "{speaker}"
            VerifiedBefore: "{'True' if context_verified else 'False'}"
            Text: "{sanitized_text}"
            JSON:
        """.strip()

        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        # Extract JSON
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if not json_match:
            return {"violationStatus": False, "violationReasons": []}

        payload = json_match.group(0)
        data = json.loads(payload)

        raw_status = str(data.get("violationStatus", "False")).strip().lower()
        status = raw_status in ("true", "yes")

        reasons = data.get("violationReasons", [])
        if not isinstance(reasons, list):
            reasons = []

        clean_reasons = sorted({r.strip() for r in reasons if str(r).strip()})

        return {"violationStatus": status, "violationReasons": clean_reasons}

    except Exception:
        return {"violationStatus": False, "violationReasons": []}


def compliance_llm_detect(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["stime", "etime"]).reset_index(drop=True)

    violation_statuses, violation_reasons = [], []
    seen_verification = False

    for _, row in df.iterrows():
        text = row["text"] or ""
        speaker = row.get("speaker", "Unknown")

        res = _qwen_predict_compliance(text, speaker, seen_verification)

        if not seen_verification:
            if any(kw in text.lower() for kw in ["verify", "verification", "dob", "date of birth", "address", "security question"]):
                seen_verification = True

        violation_statuses.append(res.get("violationStatus", False))
        violation_reasons.append(res.get("violationReasons", []))

    df["violation_present"] = violation_statuses
    df["violation_reasons"] = violation_reasons
    return df
