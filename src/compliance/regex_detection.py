import re
import pandas as pd
from typing import List

SENSITIVE_PATTERNS = [
    # Financial
    r"\b(balance|amount due|outstanding balance)\b",  
    r"\$\d+", 
    r"\b(card\s*number|cvv|cvc|expiry|expiration\s*date)\b",
    r"\b\d{16}\b",  
    r"\bssn|social\s*security\s*number\b",
    r"\bpassport\s*number\b",
    r"\bdriver'?s\s*license\b",
    r"\bdate\s*of\s*birth|dob\b",

    # Personal identifiers
    r"\b(last\s*four|ending\s*in)\b",
    r"\bssn|social\s*security\s*number\b",
    r"\bpassport\s*number\b",
    r"\bdriver'?s\s*license\b",
    r"\bdate\s*of\s*birth|dob\b",

    # Contact info
    r"\b\d{10}\b",  
    r"\b\w+@\w+\.\w+\b", 

    # Generic long numbers
    r"\b\d{8,}\b",
]

VERIFICATION_PATTERNS = [
    r"\bverify|verification|verified\b",
    r"\bdate\s*of\s*birth|dob\b",
    r"\baddress\b",
    r"\bsecurity\s*question\b",
    r"\bssn|social\s*security\s*number\b",
]

def compile_patterns(pats: List[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in pats]

SENS_RE = compile_patterns(SENSITIVE_PATTERNS)
VERIF_RE = compile_patterns(VERIFICATION_PATTERNS)

def compliance_detect_regex(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["stime", "etime"]).reset_index(drop=True)
    
    seen_verification = False
    violation_present = []
    violation_reasons = []

    for _, row in df.iterrows():
        text = row["text"]
        speaker = row["speaker"]

        # Update verification status if verification info is mentioned
        if any(p.search(text) for p in VERIF_RE):
            seen_verification = True

        sens_hits = [p.pattern for p in SENS_RE if p.search(text)]

        if speaker == "agent" and sens_hits:
            if not seen_verification:
                violation_present.append(True)
                violation_reasons.append([f"Agent disclosed before verification: {hit}" for hit in sens_hits])
            else:
                violation_present.append(False)
                violation_reasons.append([])
        elif speaker == "customer" and sens_hits:
            violation_present.append(False)
            violation_reasons.append([f"Customer disclosed: {hit}" for hit in sens_hits])
        else:
            violation_present.append(False)
            violation_reasons.append([])

    df["violation_present"] = violation_present
    df["violation_reasons"] = violation_reasons
    return df