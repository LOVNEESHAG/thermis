"""
THERMIS — Cooling Scenario Optimizer
Simulates each intervention, ranks by mean cooling & ROI.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from config import COOLING_SCENARIOS, FEATURE_COLS
from data_ingestion import apply_scenario


class CoolingOptimizer:
    """
    For each scenario:
      1. Perturb the feature matrix
      2. Run the trained model forward pass
      3. Compute mean cooling (°C), coverage, and ROI
    """

    def __init__(self, model, df: pd.DataFrame):
        self.model = model          # any object with .predict(df) → np.ndarray
        self.df    = df.copy()
        self.baseline_lst = model.predict(df)
        self.results = []

    def run_all(self) -> pd.DataFrame:
        for name, meta in COOLING_SCENARIOS.items():
            df_s = apply_scenario(self.df, name)
            pred_lst = self.model.predict(df_s)

            cooling = self.baseline_lst - pred_lst          # positive = cooler
            mean_cooling   = float(np.mean(cooling))
            max_cooling    = float(np.max(cooling))
            hot_pixels     = int(np.sum(self.baseline_lst >= 40))
            mitigated      = int(np.sum((self.baseline_lst >= 40) & (pred_lst < 40)))
            cost           = meta.get("cost_per_km2", 0)
            roi            = mean_cooling / (cost / 1e6) if cost > 0 else 0  # °C per million INR

            self.results.append({
                "scenario":      name,
                "description":   meta["description"],
                "mean_cooling_C": round(mean_cooling, 3),
                "max_cooling_C":  round(max_cooling, 3),
                "hot_pixels_mitigated": mitigated,
                "pct_mitigated":  round(100 * mitigated / max(hot_pixels, 1), 1),
                "cost_per_km2_INR": cost,
                "roi_C_per_MINR":  round(roi, 4),
                "pred_lst":       pred_lst,
            })
            print(f"  [{name:22s}]  cooling={mean_cooling:+.2f}°C  "
                  f"mitigated={mitigated}/{hot_pixels}  ROI={roi:.3f}")

        rank = pd.DataFrame([{k: v for k, v in r.items() if k != "pred_lst"}
                              for r in self.results])
        rank = rank.sort_values("mean_cooling_C", ascending=False).reset_index(drop=True)
        rank.index += 1
        self.rank_df = rank
        return rank

    def plot_comparison(self, output_dir: str = "outputs"):
        if not hasattr(self, "rank_df"):
            self.run_all()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Bar chart — mean cooling
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(self.results)))
        names   = [r["scenario"].replace("_", "\n") for r in self.results]
        coolings = [r["mean_cooling_C"] for r in self.results]
        order = np.argsort(coolings)[::-1]

        axes[0].barh([names[i] for i in order], [coolings[i] for i in order],
                     color=[colors[i] for i in order])
        axes[0].set_xlabel("Mean Cooling (°C)")
        axes[0].set_title("Cooling Effectiveness by Scenario", fontweight="bold")
        axes[0].axvline(0, color="black", linewidth=0.8)

        # ROI chart
        rois = [r["roi_C_per_MINR"] for r in self.results]
        axes[1].barh([names[i] for i in order], [rois[i] for i in order],
                     color="steelblue")
        axes[1].set_xlabel("ROI  (°C per million INR)")
        axes[1].set_title("Cost-Effectiveness (ROI)", fontweight="bold")

        plt.suptitle("THERMIS — Scenario Comparison", fontsize=13, fontweight="bold")
        plt.tight_layout()
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{output_dir}/scenario_comparison.png", dpi=150)
        plt.close()
        print(f"[Optimizer] Saved → {output_dir}/scenario_comparison.png")

    def priority_zones(self, n: int = 10) -> pd.DataFrame:
        """Return the n hottest zones most responsive to the best scenario."""
        if not self.results:
            self.run_all()
        best = max(self.results, key=lambda r: r["mean_cooling_C"])
        df_out = self.df.copy()
        df_out["baseline_LST"] = self.baseline_lst
        df_out["cooling_potential"] = self.baseline_lst - best["pred_lst"]
        df_out["priority_score"] = df_out["baseline_LST"] * df_out["cooling_potential"]
        top = df_out.nlargest(n, "priority_score")[
            ["lat", "lon", "baseline_LST", "cooling_potential", "priority_score",
             "NDVI", "NDBI", "albedo", "impervious"]
        ].reset_index(drop=True)
        top.index += 1
        return top
