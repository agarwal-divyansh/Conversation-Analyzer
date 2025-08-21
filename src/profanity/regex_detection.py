import re
import pandas as pd
from typing import List, Tuple
from better_profanity import profanity

def profanity_regex_detect(df: pd.DataFrame, custom_words: List[str] = None) -> pd.DataFrame:
    df = df.copy()
    try:
        if custom_words:
            profanity.load_censor_words(custom_words)
        else:
            profanity.load_censor_words()
        
        df["bad_present"] = df["text"].apply(profanity.contains_profanity)
        def find_words(txt: str):
            toks = re.findall(r"\b[\w@*#!$%^&()\-._]+\b", txt, flags=re.IGNORECASE)
            found = set()
            for t in toks:
                if profanity.contains_profanity(t):
                    found.add(t.lower())
            return sorted(found)

        df["bad_words"] = df["text"].apply(find_words)
        return df
    
    except Exception:
        wordlist = custom_words or [
            "shit","fuck","bitch","bastard","asshole","crap","idiot","moron","dumbass",
            "jackass","slut","whore","dick","piss","damn","hell"
        ]
        patterns = [re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE) for w in wordlist]
        
        def detect(txt: str) -> Tuple[bool, List[str]]:
            hits = []
            for pat, w in zip(patterns, wordlist):
                if pat.search(txt):
                    hits.append(w)
            return (len(hits) > 0, sorted(set(hits)))

        out = df["text"].apply(detect)
        df["bad_present"] = out.apply(lambda x: x[0])
        df["bad_words"] = out.apply(lambda x: x[1])
        
        return df