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

def _qwen_predict_profanity(text: str) -> Dict[str, any]:
    try:
        sanitized_text = text.strip().replace('"', '\\"').replace('\n', ' ')
        
        prompt = f"""
            You are a strict Profanity language detector. You have to detect the profanity status in the text and response as required below.
            Rules:
            - Profanity includes swear words, slurs, insults, or aggressive language.
            - Respond in JSON format.
            - Be factual and do not hallucinate.
            
            Format:
            {{
            "profanityStatus": "True or False",
            "profanityWords": ["list", "of", "words"]
            }}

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
                temperature=0.01,  
                top_p=0.9,
                do_sample=False,  
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
    
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if not json_match:
            return {"profanityStatus": False, "profanityWords": []}

        payload = json_match.group(0)
        data = json.loads(payload)
        
        raw_status = str(data.get("profanityStatus", "False")).strip().lower()
        status = raw_status in ("true", "yes")
        
        words = data.get("profanityWords", [])
        if not isinstance(words, list):
            words = []

        clean_words = sorted({w.strip().lower() for w in words if w.strip()})
        
        return {"profanityStatus": status, "profanityWords": clean_words}

    except Exception:
        return {"profanityStatus": "False", "profanityWords": []}

def profanity_llm_detect(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    statuses, words = [], []
    for t in df["text"].fillna(""):
        res = _qwen_predict_profanity(t)
        statuses.append(bool(res.get("profanityStatus", False)))
        words.append(res.get("profanityWords", []))
    df["bad_present"] = statuses
    df["bad_words"] = words
    
    return df