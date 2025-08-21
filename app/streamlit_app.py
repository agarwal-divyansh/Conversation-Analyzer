import streamlit as st

from src.utils.load_conversation import load_uploaded_conversation, to_dataframe
from src.profanity.regex_detection import profanity_regex_detect
from src.profanity.llm_detection import profanity_llm_detect
from src.compliance.regex_detection import compliance_detect_regex
from src.compliance.llm_detection import compliance_llm_detect
from src.call_analysis.metrics import compute_call_metrics, metrics_chart

# Streamlit UI
st.set_page_config(page_title="Conversation Analyzer for Prodigal", layout="wide")
st.title("Conversation Analyzer (Profanity • Compliance • Metrics)")

if "start_process" not in st.session_state:
    st.session_state["start_process"] = False
if "df" not in st.session_state:
    st.session_state["df"] = None

with st.sidebar:
    st.header("Inputs")
    uploaded = st.file_uploader(
        "Upload File (YAML or JSON)", 
        type=["yaml", "yml", "json"]
    )

    approach = st.selectbox("Analysis Approach", ["Pattern Matching", "LLM"])
    entity = st.selectbox("Entity to Analyze", ["Profanity", "Compliance"])

    custom_words_input = st.text_area(
        "Custom bad words (comma-separated, optional)",
        value=""
    )
    custom_words = [w.strip() for w in custom_words_input.split(",") if w.strip()]

    st.markdown("---")
    st.subheader("Metrics")
    show_metrics = st.checkbox("Show Silence & Overtalk", value=True)
    
    start_process = st.button("Start Analysis", use_container_width=True, type="primary") 
    if start_process:
        st.session_state["start_process"] = True

if uploaded is not None:
    utterances = load_uploaded_conversation(uploaded)
    df = to_dataframe(utterances)
    st.session_state["df"] = df
    st.success(f"Loaded {len(df)} utterances • Chat Duration: {df['etime'].max() - df['stime'].min():.1f}s")
    
    tab1, tab2, tab3 = st.tabs(["Preview", "Analysis Results", "Call Quality Metrics"])
    
    with tab1:   
        st.subheader("Conversation Preview")
        st.dataframe(df, use_container_width=True)

    with tab2:
        if st.session_state["start_process"]:
            st.subheader("Analysis Results")

            if entity == "Profanity":
                if approach.startswith("Pattern Matching"):
                    out = profanity_regex_detect(df, custom_words=custom_words or None)
                else:
                    out = profanity_llm_detect(df)

                overall_flag = bool(out["bad_present"].any())
                st.markdown(f"Profanity Present: **{'Yes' if overall_flag else 'No'}**")

                hits = out[out["bad_present"]]
                if hits.empty:
                    st.success("No profane content detected.")
                else:
                    st.error("Profane content detected")
                    st.dataframe(hits[["speaker", "text", "stime", "etime"]], use_container_width=True)

            elif entity == "Compliance":
                if approach.startswith("Pattern Matching"):
                    comp = compliance_detect_regex(df)
                else:
                    comp = compliance_llm_detect(df)
                    
                overall_flag = bool(comp["violation_present"].any())
                st.markdown(f"Privacy and Compliance Violation: **{'Yes' if overall_flag else 'No'}**")

                vio = comp[comp["violation_present"]]
                if vio.empty:
                    st.success("No violations detected during conversation.")
                else:
                    st.error("**Violation Utterances** (Agent shared sensitive info before verification)")
                    st.dataframe(vio[["speaker", "text", "stime", "etime"]], use_container_width=True)

    with tab3:
        if show_metrics:
            st.subheader("Call Quality Analysis")
            m = compute_call_metrics(df)
            
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1: st.metric("Total Duration (s)", f"{m['duration']:.1f}")
            with c2: st.metric("Silence %", f"{m['silence_pct']:.1f}%")
            with c3: st.metric("Overtalk %", f"{m['overtalk_pct']:.1f}%")
            with c4: st.metric("Dominance %", f"{m['dominance_pct']:.1f}%")
            with c5: st.metric("Call Quality Index", f"{m['call_quality_index']:.1f}")

            st.markdown("### Visualizations")
            metrics_chart(m, df)
            
if uploaded is None:
    st.info("Upload a YAML/JSON file to begin analysis.")