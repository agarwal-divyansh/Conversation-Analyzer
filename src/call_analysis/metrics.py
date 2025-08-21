import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from typing import Dict

def compute_call_metrics(df: pd.DataFrame) -> Dict[str, float]:
    df = df.copy().sort_values("stime").reset_index(drop=True)
    total_time = df["etime"].max() - df["stime"].min()

    df["duration"] = df["etime"] - df["stime"]
    df["word_count"] = df["text"].str.split().str.len().fillna(0)

    overtalk, silence = 0.0, 0.0
    for i in range(1, len(df)):
        prev_end = df.loc[i-1, "etime"]
        curr_start, curr_end = df.loc[i, "stime"], df.loc[i, "etime"]

        if curr_start < prev_end: 
            overtalk += min(curr_end, prev_end) - curr_start
        if curr_start > prev_end: 
            silence += curr_start - prev_end

    # --- Dominance (who talks more) ---
    speaker_time = df.groupby("speaker")["duration"].sum().to_dict()
    total_speaker_talk = sum(speaker_time.values())
    dominance = (max(speaker_time.values()) / total_speaker_talk) * 100 if total_speaker_talk > 0 else 0

    # --- Silence Latency (long utterances vs. words) ---
    avg_time_per_word = (df["duration"].sum() / df["word_count"].sum()) if df["word_count"].sum() > 0 else 0.5
    latency = df.apply(
        lambda r: max(0, r["duration"] - (r["word_count"] * avg_time_per_word)),
        axis=1
    ).sum()

    return {
        "duration": total_time,
        "silence": silence,
        "overtalk": overtalk,
        "speaker_time": speaker_time,
        "silence_pct": (silence / total_time) * 100 if total_time > 0 else 0,
        "overtalk_pct": (overtalk / total_time) * 100 if total_time > 0 else 0,
        "dominance_pct": dominance,
        "silence_latency_pct": (latency / total_time) * 100 if total_time > 0 else 0,
        "call_quality_index": 100 - (
            (0.3 * (overtalk / total_time) * 100) +
            (0.3 * dominance) +
            (0.2 * (silence / total_time) * 100) +
            (0.2 * (latency / total_time) * 100)
        )
    }

def metrics_chart(metrics: Dict[str, float], df: pd.DataFrame):
    st.markdown("### Call Quality Insights")
    st.write(f"- **Silence**: {metrics['silence_pct']:.1f}% of the call was silent → pauses where no one was talking.")
    st.write(f"- **Overtalk**: {metrics['overtalk_pct']:.1f}% overlap → people talking over each other.")
    st.write(f"- **Dominance**: {metrics['dominance_pct']:.1f}% → one side spoke much more.")
    st.write(f"- **Silence Latency**: {metrics['silence_latency_pct']:.1f}% → long pauses with few words (hesitation/info lookup).")
    st.write(f"- **Call Quality Index**: {metrics['call_quality_index']:.1f}/100 → combined score (higher is better).")

    # --- Bar Chart ---
    df_metrics = pd.DataFrame({
        "Metric": ["Silence %", "Overtalk %", "Dominance %", "Silence Latency %"],
        "Value": [metrics["silence_pct"], metrics["overtalk_pct"], metrics["dominance_pct"], metrics["silence_latency_pct"]]
    })
    fig_bar = px.bar(
        df_metrics, x="Metric", y="Value", 
        color="Metric", text="Value", 
        title="Call Quality Metrics (%)", 
        color_discrete_sequence=px.colors.sequential.Viridis
    )
    fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig_bar.update_layout(yaxis=dict(title="Percentage", range=[0, 100]))
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- Timeline Chart ---
    df = df.copy().sort_values("stime").reset_index(drop=True)
    df["duration"] = df["etime"] - df["stime"]

    timeline_data = []

    for _, row in df.iterrows():
        timeline_data.append(dict(
            start=row["stime"], end=row["etime"], label=row["speaker"], text=row["text"]
        ))

    for i in range(1, len(df)):
        prev_end = df.loc[i-1, "etime"]
        curr_start = df.loc[i, "stime"]
        if curr_start > prev_end:
            timeline_data.append(dict(
                start=prev_end, end=curr_start, label="Silence", text="Pause"
            ))

    for i in range(1, len(df)):
        prev_row = df.loc[i-1]
        curr_row = df.loc[i]
        overlap_start = max(prev_row["stime"], curr_row["stime"])
        overlap_end = min(prev_row["etime"], curr_row["etime"])
        
        if overlap_end > overlap_start: 
            timeline_data.append(dict(
                start=overlap_start,
                end=overlap_end,
                label="Overtalk",
                text=f"Simultaneous speaking ({prev_row['speaker']} & {curr_row['speaker']})"
            ))

    tl_df = pd.DataFrame(timeline_data)
    tl_df["duration"] = tl_df["end"] - tl_df["start"]
    
    tl_df["label"] = tl_df["label"].str.title()
    color_map = {"Agent": "blue", "Customer": "green", "Overtalk": "red", "Silence": "gray"}
    stack_order = ["Agent", "Customer", "Overtalk", "Silence"]

    fig_timeline = go.Figure()

    for label in stack_order:
        group = tl_df[tl_df["label"] == label]
        if not group.empty:
            fig_timeline.add_trace(go.Bar(
                x=group["duration"],
                y=["Conversation"]*len(group),
                base=group["start"],
                orientation="h",
                name=label,
                marker=dict(color=color_map[label]),
                customdata=group["text"],
                hovertemplate="Type: %{name}<br>Start: %{base:.1f}s<br>End: %{x+base:.1f}s<br>Text: %{customdata}<extra></extra>"
            ))

    fig_timeline.update_layout(
        barmode="stack",
        title="Conversation Timeline (Agent • Customer • Silence • Overtalk)",
        xaxis_title="Time (s)",
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", y=-0.3)
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

    # --- Speaker Contribution (Pie) ---
    speaker_df = pd.DataFrame({
        "Speaker": list(metrics["speaker_time"].keys()),
        "Talk Time (s)": list(metrics["speaker_time"].values())
    })
    speaker_df["% of Call"] = (speaker_df["Talk Time (s)"] / speaker_df["Talk Time (s)"].sum()) * 100

    fig_pie = px.pie(speaker_df, values="% of Call", names="Speaker", title="Speakers Contribution in Call")
    st.plotly_chart(fig_pie, use_container_width=True)
    st.dataframe(speaker_df, use_container_width=True)