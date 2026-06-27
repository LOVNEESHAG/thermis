"""
THERMIS — Streamlit Dashboard
Run:  streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="THERMIS — Urban Heat AI",
    page_icon="🌡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, #B71C1C, #FF5722, #FF9800);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #1E1E1E; border-radius: 12px; padding: 16px;
        border-left: 4px solid #FF5722;
    }
    .stMetric label { font-size: 0.75rem !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/temperature.png", width=60)
    st.title("THERMIS")
    st.caption("Thermal Heat & Environmental Risk Mapping with Intelligent Systems")
    st.divider()

    city = st.selectbox("🏙 Select City", ["Jaipur", "Delhi", "Mumbai", "Bengaluru"])
    n_pixels = st.slider("Synthetic Pixels", 1000, 10000, 3000, 500)
    run_btn = st.button("🚀 Run Pipeline", type="primary", use_container_width=True)
    st.divider()
    st.caption("Bhartiya Antariksh Hackathon 2026")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🌡 THERMIS — Urban Heat Mitigation AI</div>',
            unsafe_allow_html=True)
st.markdown("**Geospatial AI/ML system** for detecting UHI hotspots and optimising cooling interventions")
st.divider()

# ── Pipeline Runner ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_pipeline(city: str, n_pixels: int):
    """Run THERMIS pipeline and cache results."""
    import subprocess, sys
    subprocess.run(
        [sys.executable, "main.py", "--city", city, "--pixels", str(n_pixels)],
        capture_output=True, text=True
    )

    # Load outputs
    outputs = {}
    outdir = Path("outputs")

    if (outdir / "raw_data.csv").exists():
        outputs["df"] = pd.read_csv(outdir / "raw_data.csv")
    if (outdir / "results_summary.json").exists():
        with open(outdir / "results_summary.json") as f:
            outputs["summary"] = json.load(f)
    if (outdir / "scenario_ranking.csv").exists():
        outputs["scenarios"] = pd.read_csv(outdir / "scenario_ranking.csv", index_col=0)
    if (outdir / "priority_zones.csv").exists():
        outputs["priority"] = pd.read_csv(outdir / "priority_zones.csv", index_col=0)

    return outputs


# ── Run or Load ───────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("🛰 Running THERMIS pipeline..."):
        outputs = run_pipeline(city, n_pixels)
    st.success("✅ Pipeline complete!")
else:
    outdir = Path("outputs")
    outputs = {}
    if (outdir / "raw_data.csv").exists():
        outputs["df"] = pd.read_csv(outdir / "raw_data.csv")
    if (outdir / "results_summary.json").exists():
        with open(outdir / "results_summary.json") as f:
            outputs["summary"] = json.load(f)
    if (outdir / "scenario_ranking.csv").exists():
        outputs["scenarios"] = pd.read_csv(outdir / "scenario_ranking.csv", index_col=0)
    if (outdir / "priority_zones.csv").exists():
        outputs["priority"] = pd.read_csv(outdir / "priority_zones.csv", index_col=0)

    if not outputs:
        st.info("👈 Click **Run Pipeline** in the sidebar to start the analysis.")
        st.stop()

# ── Metrics Row ───────────────────────────────────────────────────────────────
if "summary" in outputs:
    s = outputs["summary"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🏙 City",          s.get("city", "—"))
    c2.metric("🛰 Pixels",        f"{s.get('pixels_analysed', 0):,}")
    c3.metric("🌡 Mean LST",      f"{s.get('mean_LST_C', 0):.1f} °C")
    c4.metric("🔥 Hotspot %",     f"{s.get('hotspot_pct', 0):.1f} %")
    c5.metric("📊 XGB R²",        s.get("xgb_metrics", {}).get("R2", "—"))
    st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🗺 LST Maps", "🔥 Hotspots", "📊 Feature Analysis", "🌿 Scenarios", "📍 Priority Zones"]
)

# ── Tab 1: LST Maps ──────────────────────────────────────────────────────────
with tab1:
    st.subheader("Land Surface Temperature & UHI Intensity")
    col1, col2 = st.columns(2)
    for fname, label, col in [
        ("lst_map.png", "LST Map (°C)", col1),
        ("uhi_map.png", "UHI Intensity (ΔT from mean)", col2),
    ]:
        p = Path("outputs") / fname
        if p.exists():
            col.image(str(p), use_container_width=True, caption=label)
        else:
            col.info(f"Run pipeline to generate {fname}")

    # Interactive scatter using streamlit native
    if "df" in outputs:
        df = outputs["df"]
        st.subheader("Interactive LST Scatter")
        sample = df.sample(min(2000, len(df)), random_state=42)
        fig, ax = plt.subplots(figsize=(10, 5))
        sc = ax.scatter(sample["lon"], sample["lat"], c=sample["LST"],
                        cmap="inferno", s=4, alpha=0.8)
        plt.colorbar(sc, ax=ax, label="LST (°C)")
        ax.set_title(f"Land Surface Temperature — {s.get('city', city)}", fontweight="bold")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        st.pyplot(fig)
        plt.close()

# ── Tab 2: Hotspots ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("UHI Hotspot Classification")
    col1, col2 = st.columns(2)
    for fname, label, col in [
        ("hotspot_classes.png", "Hotspot Classes", col1),
        ("hotspot_proba.png",   "Hotspot Probability", col2),
    ]:
        p = Path("outputs") / fname
        if p.exists():
            col.image(str(p), use_container_width=True, caption=label)

    if "df" in outputs:
        df = outputs["df"]
        if "hotspot_class" in df.columns:
            from config import UHI_CLASSES
            dist = df["hotspot_class"].value_counts().sort_index()
            labels = [UHI_CLASSES[i]["label"] for i in dist.index]
            colors = [UHI_CLASSES[i]["color"] for i in dist.index]

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(labels, dist.values, color=colors, edgecolor="white")
            ax.set_ylabel("Pixel Count")
            ax.set_title("Hotspot Class Distribution", fontweight="bold")
            for i, v in enumerate(dist.values):
                ax.text(i, v + 20, f"{100*v/len(df):.1f}%", ha="center", fontsize=9)
            st.pyplot(fig)
            plt.close()

# ── Tab 3: Feature Analysis ──────────────────────────────────────────────────
with tab3:
    st.subheader("SHAP Feature Importance — Urban Heat Drivers")
    p = Path("outputs/shap_importance.png")
    if p.exists():
        st.image(str(p), use_container_width=True)
    else:
        st.info("SHAP plot generated after pipeline run.")

    if "df" in outputs:
        df = outputs["df"]
        st.subheader("Feature Correlation with LST")
        from config import FEATURE_COLS
        corr = df[FEATURE_COLS + ["LST"]].corr()["LST"].drop("LST").sort_values()
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["#B71C1C" if v > 0 else "#1565C0" for v in corr.values]
        corr.plot(kind="barh", ax=ax, color=colors)
        ax.set_title("Pearson Correlation with LST", fontweight="bold")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Correlation Coefficient")
        st.pyplot(fig)
        plt.close()

# ── Tab 4: Scenarios ─────────────────────────────────────────────────────────
with tab4:
    st.subheader("Cooling Scenario Comparison")
    p = Path("outputs/scenario_comparison.png")
    if p.exists():
        st.image(str(p), use_container_width=True)

    if "scenarios" in outputs:
        df_sc = outputs["scenarios"]
        st.subheader("Ranking Table")

        def highlight_best(row):
            return ["background-color: #1B5E20; color: white"
                    if row.name == df_sc.index[0] else "" for _ in row]

        display_cols = ["scenario", "description", "mean_cooling_C",
                        "max_cooling_C", "pct_mitigated",
                        "cost_per_km2_INR", "roi_C_per_MINR"]
        st.dataframe(
            df_sc[display_cols].style.apply(highlight_best, axis=1),
            use_container_width=True,
        )

        best = df_sc.iloc[0]
        st.success(f"🏆 **Best Scenario:** {best['scenario']}  |  "
                   f"Mean cooling = **{best['mean_cooling_C']:.2f}°C**  |  "
                   f"Pixels mitigated = **{best['pct_mitigated']:.1f}%**")

# ── Tab 5: Priority Zones ─────────────────────────────────────────────────────
with tab5:
    st.subheader("High-Priority Intervention Zones")
    if "priority" in outputs:
        df_p = outputs["priority"]
        st.dataframe(df_p.style.background_gradient(subset=["baseline_LST"],
                                                     cmap="RdYlGn_r"),
                     use_container_width=True)

        fig, ax = plt.subplots(figsize=(9, 5))
        sc = ax.scatter(df_p["lon"], df_p["lat"],
                        c=df_p["baseline_LST"], cmap="RdYlBu_r",
                        s=120, edgecolors="black", linewidths=0.5, zorder=5)
        plt.colorbar(sc, ax=ax, label="Baseline LST (°C)")
        for i, row in df_p.iterrows():
            ax.annotate(str(i), (row["lon"], row["lat"]),
                        fontsize=7, ha="center", va="center", color="white", fontweight="bold")
        ax.set_title("Top Priority Intervention Zones", fontweight="bold")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        st.pyplot(fig)
        plt.close()
    else:
        st.info("Run pipeline to generate priority zones.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("THERMIS v2.0 — Bhartiya Antariksh Hackathon 2026 | "
           "Thermal Heat & Environmental Risk Mapping with Intelligent Systems")
