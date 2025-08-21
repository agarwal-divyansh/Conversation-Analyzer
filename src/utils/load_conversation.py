import yaml
import json
import io
import re
import pandas as pd
from typing import List, Dict

def clean_text(text: str) -> str:
    text = text or ""
    return re.sub(r"\s+", " ", text.strip())

def load_uploaded_conversation(file: io.BytesIO) -> List[Dict]:
    name = file.name.lower()
    content = file.read()
    file.seek(0)

    if name.endswith((".yml", ".yaml")):
        data = yaml.safe_load(content)
    elif name.endswith(".json"):
        data = json.loads(content.decode("utf-8"))
    else:
        try:
            data = yaml.safe_load(content)
        except Exception:
            data = json.loads(content.decode("utf-8"))

    if isinstance(data, dict) and "utterances" in data:
        data = data["utterances"]

    if not isinstance(data, list):
        raise ValueError("Uploaded file must contain a list of utterance objects.")

    rows = []
    for ut in data:
        rows.append({
            "speaker": str(ut.get("speaker", "")).strip(),
            "text": clean_text(ut.get("text", "")),
            "stime": float(ut.get("stime", 0)),
            "etime": float(ut.get("etime", 0)),
        })
    return rows

def to_dataframe(utterances: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(utterances, columns=["speaker", "text", "stime", "etime"])
    
    df["speaker"] = df["speaker"].str.lower()
    df["text"] = df["text"].astype(str)
    df["stime"] = pd.to_numeric(df["stime"], errors="coerce").fillna(0.0)
    df["etime"] = pd.to_numeric(df["etime"], errors="coerce").fillna(0.0)
    
    df = df[df["etime"] >= df["stime"]].reset_index(drop=True)
    return df