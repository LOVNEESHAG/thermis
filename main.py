"""
THERMIS — Main Pipeline
Usage:
  python main.py                         # synthetic data, Jaipur
  python main.py --city Delhi            # synthetic data, Delhi
  python main.py --city Jaipur --gee     # real GEE satellite data
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from config import DEFAULT_CITY, OUTPUT_DIR
from data_ingestion import SyntheticDataGenerator, GEEDataIngestion
from models import UHIXGBoost, PINNModel, HotspotClassifier
from optimizer import CoolingOptimizer


# ────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="THERMIS Urban Heat Mitigation Pipeline")
    p.add_argument("--city",    default=DEFAULT_CITY, help="City name (see config.py)")
    p.add_argument("--gee",     action="store_true",  help="Use Google Earth Engine data")
    p.add_argument("--pixels",  type=int, default=5000, help="Synthetic pixel count")
    p.add_argument("--outdir",  default=OUTPUT_DIR,   help="Output directory")
    return p.parse_args()


# ────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=" * 60)
    print("  THERMIS — Urban Heat Mitigation AI System")
    print("  Bhartiya Antariksh Hackathon 2026")
    print("=" * 60)

    # ── Step 1: Data Ingestion ────────────────────────────────────────────
    print(f"\n[1/5] Ingesting data for {args.city} ...")
    if args.gee:
        try:
            ingestion = GEEDataIngestion(city=args.city)
            df = ingestion.fetch()
        except Exception as e:
            print(f"  GEE failed ({e}), falling back to synthetic data.")
            df = SyntheticDataGenerator(n_pixels=args.pixels).generate()
    else:
        df = SyntheticDataGenerator(n_pixels=args.pixels).generate()

    df.to_csv(f"{args.outdir}/raw_data.csv", index=False)
    print(f"  Saved raw data → {args.outdir}/raw_data.csv  ({len(df):,} pixels)")

    # ── Step 2: XGBoost + SHAP ───────────────────────────────────────────
    print("\n[2/5] Training XGBoost LST predictor + SHAP analysis ...")
    xgb_model = UHIXGBoost()
    xgb_model.train(df)
    xgb_model.plot_shap(output_dir=args.outdir)

    # ── Step 3: PINN ─────────────────────────────────────────────────────
    print("\n[3/5] Training Physics-Informed Neural Network ...")
    pinn_model = PINNModel()
    pinn_model.train(df)

    # ── Step 4: Hotspot Classification ───────────────────────────────────
    print("\n[4/5] Classifying UHI hotspots ...")
    df["LST_pred"]      = xgb_model.predict(df)
    df["hotspot_class"] = HotspotClassifier.classify(df["LST"].values)

    HotspotClassifier.plot(df, output_dir=args.outdir)
    _plot_maps(df, args.outdir)

    class_dist = df["hotspot_class"].value_counts().sort_index()
    print("  UHI class distribution:")
    from config import UHI_CLASSES
    for cls, cnt in class_dist.items():
        print(f"    {UHI_CLASSES[cls]['label']:10s}: {cnt:5d} pixels "
              f"({100*cnt/len(df):.1f}%)")

    # ── Step 5: Cooling Scenario Optimization ────────────────────────────
    print("\n[5/5] Optimising cooling scenarios ...")
    optimizer = CoolingOptimizer(model=xgb_model, df=df)
    rank_df   = optimizer.run_all()
    optimizer.plot_comparison(output_dir=args.outdir)

    priority  = optimizer.priority_zones(n=20)
    rank_df.to_csv(f"{args.outdir}/scenario_ranking.csv")
    priority.to_csv(f"{args.outdir}/priority_zones.csv")
    print(f"  Saved → {args.outdir}/scenario_ranking.csv")
    print(f"  Saved → {args.outdir}/priority_zones.csv")

    # ── Summary JSON ─────────────────────────────────────────────────────
    summary = {
        "city": args.city,
        "pixels_analysed": len(df),
        "xgb_metrics": xgb_model.metrics,
        "mean_LST_C": round(float(df["LST"].mean()), 2),
        "hotspot_pct": round(100 * (df["hotspot_class"] >= 2).sum() / len(df), 1),
        "best_scenario": rank_df.iloc[0]["scenario"],
        "best_cooling_C": float(rank_df.iloc[0]["mean_cooling_C"]),
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(f"{args.outdir}/results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"  ✅  Pipeline complete in {summary['runtime_s']}s")
    print(f"  📊  XGBoost R² = {summary['xgb_metrics']['R2']}")
    print(f"  🌡   Mean LST  = {summary['mean_LST_C']} °C")
    print(f"  🔥  Hotspot pixels (Hot+Extreme): {summary['hotspot_pct']}%")
    print(f"  🏆  Best scenario: {summary['best_scenario']}  "
          f"(cooling = {summary['best_cooling_C']:.2f}°C)")
    print(f"  📁  All outputs → ./{args.outdir}/")
    print("=" * 60)
    return summary


# ── Helper Plots ─────────────────────────────────────────────────────────────
def _plot_maps(df: pd.DataFrame, output_dir: str):
    fig, ax = plt.subplots(figsize=(8, 6))
    uhi = df["LST"] - df["LST"].mean()
    sc = ax.scatter(df["lon"], df["lat"], c=uhi, cmap="RdBu_r",
                    vmin=-8, vmax=8, s=5, alpha=0.8)
    plt.colorbar(sc, ax=ax, label="UHI Intensity (°C above mean)")
    ax.set_title("Urban Heat Island Intensity Map", fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    plt.tight_layout()
    fig.savefig(f"{output_dir}/uhi_map.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    sc2 = ax.scatter(df["lon"], df["lat"], c=df["LST"],
                     cmap="inferno", s=5, alpha=0.8)
    plt.colorbar(sc2, ax=ax, label="LST (°C)")
    ax.set_title("Land Surface Temperature (LST)", fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    plt.tight_layout()
    fig.savefig(f"{output_dir}/lst_map.png", dpi=150)
    plt.close()

    # Hotspot probability (proxy: normalised LST)
    fig, ax = plt.subplots(figsize=(8, 6))
    proba = (df["LST"] - df["LST"].min()) / (df["LST"].max() - df["LST"].min())
    sc3 = ax.scatter(df["lon"], df["lat"], c=proba, cmap="YlOrRd", s=5, alpha=0.8)
    plt.colorbar(sc3, ax=ax, label="Hotspot Probability")
    ax.set_title("UHI Hotspot Probability Map", fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    plt.tight_layout()
    fig.savefig(f"{output_dir}/hotspot_proba.png", dpi=150)
    plt.close()
    print(f"  Saved maps → {output_dir}/{{uhi,lst,hotspot_proba}}_map.png")


if __name__ == "__main__":
    main()
