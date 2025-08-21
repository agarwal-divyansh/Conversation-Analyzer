# Conversation Analyzer (Profanity • Compliance • Metrics)

This project analyzes debt collection conversations to check for **profanity**, **privacy and compliance violations**, and **call quality metrics**.

## Features
- **Profanity Detection**
  - Regex-based (`better-profanity`)
  - LLM-based (Qwen2.5-7B-Instruct)
- **Compliance Detection**
  - Rule engine (sensitive info shared before verification)
  - LLM-based (Qwen2.5-7B-Instruct)
- **Call Metrics**
  - Silence %
  - Overtalk %

## Structure
- `data/` → Sample YAML conversation
- `src/` → Core analysis modules
- `app/` → Streamlit app
- `reports/` → Technical report

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py