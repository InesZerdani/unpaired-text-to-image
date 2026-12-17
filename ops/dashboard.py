"""Operations dashboard: traffic, success, latency, cascade, tokens, quality, SLOs and alerts.

It reads the JSON log of the API (LOG_FILE of api.py), so every figure comes from real requests,
and the alert file of ops/alert.py.

Run: uv run streamlit run ops/dashboard.py -- --log data/api.jsonl --alerts data/alerts.jsonl
"""

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from alert import read, slos

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path, default=Path("data/api.jsonl"))
parser.add_argument("--alerts", type=Path, default=Path("data/alerts.jsonl"))
args = parser.parse_args()

st.set_page_config(page_title="Exploitation", layout="wide")
st.title("Exploitation de l'API")
lines = read(args.log)
if not lines:
    st.info(f"Aucune requête dans {args.log}.")
    st.stop()
now = datetime.now(UTC)
log = pd.DataFrame(lines)
log["ts"] = pd.to_datetime(log["ts"])
minutes = st.slider("Fenêtre (minutes)", 1, 24 * 60, 60)
recent = log[log["ts"] >= now - timedelta(minutes=minutes)]
served = recent[recent["route"].isin(["/request", "/generate"])]

st.header("Trafic et succès")
cols = st.columns(4)
cols[0].metric("Requêtes servies", len(served))
cols[1].metric("Succès (non 5xx)", f"{(served['status'] < 500).mean():.1%}" if len(served) else "-")
latency = served["latency_ms"].to_numpy()
cols[2].metric("Latence P50", f"{np.percentile(latency, 50) / 1000:.2f} s" if len(latency) else "-")
cols[3].metric("Latence P95", f"{np.percentile(latency, 95) / 1000:.2f} s" if len(latency) else "-")
per_minute = recent.set_index("ts").groupby([pd.Grouper(freq="1min"), "status"]).size()
st.bar_chart(per_minute.unstack(fill_value=0))

st.header("Cascade multi-LLM et coût")
reads = recent[recent["cascade"].notna()] if "cascade" in recent else recent.iloc[:0]
if len(reads):
    cols = st.columns(4)
    cols[0].metric("Lectures en mode dégradé", f"{reads['degraded'].mean():.1%}")
    tokens = f"{reads['tokens_in'].sum():.0f} / {reads['tokens_out'].sum():.0f}"
    cols[1].metric("Tokens entrée / sortie", tokens)
    cols[2].metric("Tokens par demande", f"{(reads['tokens_in'] + reads['tokens_out']).mean():.0f}")
    cols[3].metric("Latence LLM P95", f"{np.percentile(reads['llm_ms'], 95):.0f} ms")
    st.bar_chart(reads.groupby(["cascade", "decision"]).size().unstack(fill_value=0))
else:
    st.info("Aucune demande libre dans la fenêtre.")

st.header("Qualité des images")
if "n" in served and served["n"].notna().any():
    made, rejected = served["n"].sum(), served["rejected"].sum()
    st.metric("Images conformes au classifieur", f"{1 - rejected / made:.1%}", f"{made:.0f} images")

st.header("SLO")
rows = [
    {
        "SLO": s["slo"],
        "objectif": f"{s['objective']} ≥ {s['target']:.0%}",
        "fenêtre": f"{s['window_s'] // 60} min",
        "mesuré": "-" if s["sli"] is None else f"{s['sli']:.1%} sur {s['total']}",
        "état": "-" if s["met"] is None else "tenu" if s["met"] else "manqué",
    }
    for s in slos(lines, now)
]
st.table(pd.DataFrame(rows))

st.header("Alertes")
alerts = read(args.alerts)
if alerts:
    st.dataframe(pd.DataFrame(alerts)[["ts", "rule", "state", "sli", "target", "events", "action"]])
else:
    st.info("Aucune alerte enregistrée.")
