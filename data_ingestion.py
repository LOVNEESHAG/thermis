"""
THERMIS — Data Ingestion Module
Supports:
  1. Google Earth Engine (real satellite data)
  2. Physics-guided synthetic data (offline / no API keys needed)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from config import CITY_CONFIGS, DEFAULT_CITY, FEATURE_COLS, TARGET_COL, COOLING_SCENARIOS

# ── Optional imports ─────────────────────────────────────────────────────────
try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False


# ────────────────────────────────────────────────────────────────────────────
# 1.  GEE Connector
# ────────────────────────────────────────────────────────────────────────────
class GEEDataIngestion:
    """Pull Landsat-9 / Sentinel-2 data via Google Earth Engine."""

    def __init__(self, city: str = DEFAULT_CITY, project: str = "thermis-hackathon"):
        if not GEE_AVAILABLE:
            raise ImportError("earthengine-api not installed. Run: pip install earthengine-api")
        ee.Authenticate()
        ee.Initialize(project=project)
        cfg = CITY_CONFIGS[city]
        self.roi = ee.Geometry.Rectangle(
            [cfg["bbox"][1], cfg["bbox"][0], cfg["bbox"][3], cfg["bbox"][2]]
        )
        self.city = city

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _add_lst(image):
        """Derive LST from Landsat-9 Band 10 (thermal)."""
        thermal = image.select("ST_B10").multiply(0.00341802).add(149.0)
        lst_celsius = thermal.subtract(273.15)
        return image.addBands(lst_celsius.rename("LST"))

    @staticmethod
    def _add_indices(image):
        nir  = image.select("SR_B5")
        red  = image.select("SR_B4")
        swir = image.select("SR_B6")
        green = image.select("SR_B3")
        blue  = image.select("SR_B2")

        ndvi = nir.subtract(red).divide(nir.add(red)).rename("NDVI")
        ndbi = swir.subtract(nir).divide(swir.add(nir)).rename("NDBI")
        ndwi = green.subtract(nir).divide(green.add(nir)).rename("NDWI")

        # Simple albedo approximation
        albedo = (blue.multiply(0.356)
                  .add(red.multiply(0.130))
                  .add(nir.multiply(0.373))
                  .add(swir.multiply(0.085))
                  .add(image.select("SR_B7").multiply(0.072))
                  .subtract(0.0018)).rename("albedo")

        return image.addBands([ndvi, ndbi, ndwi, albedo])

    def fetch(self, start: str = "2024-04-01", end: str = "2024-06-30") -> pd.DataFrame:
        collection = (
            ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
            .filterBounds(self.roi)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUD_COVER", 20))
            .map(self._add_indices)
            .map(self._add_lst)
        )
        median = collection.median().clip(self.roi)

        # Sample to points
        samples = median.select(FEATURE_COLS + [TARGET_COL]).sample(
            region=self.roi, scale=30, numPixels=5000, seed=42, geometries=True
        )
        feats = samples.getInfo()["features"]
        records = [f["properties"] for f in feats]
        df = pd.DataFrame(records).dropna()
        print(f"[GEE] Fetched {len(df):,} pixels for {self.city}")
        return df


# ────────────────────────────────────────────────────────────────────────────
# 2.  Physics-Guided Synthetic Data Generator
# ────────────────────────────────────────────────────────────────────────────
class SyntheticDataGenerator:
    """
    Generates realistic urban feature + LST data using:
      • Perlin-like noise for spatial correlation
      • Energy-balance equation:  LST = f(NDVI, NDBI, albedo, NDWI, pop_density, …)
    """

    def __init__(self, n_pixels: int = 5000, seed: int = 42):
        self.n = n_pixels
        self.rng = np.random.default_rng(seed)

    # ── noise helper ─────────────────────────────────────────────────────────
    def _smooth_noise(self, low: float, high: float, smooth: float = 0.7) -> np.ndarray:
        raw = self.rng.uniform(low, high, self.n)
        # simple auto-correlated smoothing
        for _ in range(int(smooth * 10)):
            raw = np.convolve(raw, np.ones(3) / 3, mode="same")
        return np.clip(raw, low, high)

    # ── feature generation ───────────────────────────────────────────────────
    def generate(self) -> pd.DataFrame:
        n = self.n
        rng = self.rng

        # Spatial coordinates (grid within city bbox)
        lat = rng.uniform(26.75, 26.99, n)
        lon = rng.uniform(75.65, 76.00, n)

        # Urban density proxy (distance from city centre)
        center_lat, center_lon = 26.91, 75.79
        dist = np.sqrt((lat - center_lat)**2 + (lon - center_lon)**2)
        urban_factor = 1 - dist / dist.max()

        # Core spectral indices
        NDVI       = np.clip(self._smooth_noise(-0.1, 0.7) - urban_factor * 0.3, -0.1, 0.7)
        NDBI       = np.clip(self._smooth_noise(-0.3, 0.6) + urban_factor * 0.25, -0.3, 0.6)
        NDWI       = np.clip(self._smooth_noise(-0.5, 0.3) - urban_factor * 0.15, -0.5, 0.3)
        albedo     = np.clip(0.12 + NDBI * 0.15 - NDVI * 0.08 + rng.normal(0, 0.02, n), 0.05, 0.55)
        impervious = np.clip(urban_factor + rng.normal(0, 0.1, n), 0, 1)
        elevation  = self._smooth_noise(270, 490, smooth=0.9)
        pop_density = np.clip(urban_factor * 18000 + rng.normal(0, 1500, n), 100, 22000)
        road_density = np.clip(urban_factor * 12 + rng.normal(0, 1, n), 0, 20)

        # ── Physics-informed LST (energy balance approximation) ───────────────
        # Stefan-Boltzmann simplified:
        #   Q_net ≈ S↓(1-α) - ε·σ·T⁴  →  T↑ with ↓α, ↓NDVI, ↑NDBI, ↑impervious
        T_base = 38.0  # mean summer LST for Jaipur (°C)
        LST = (
            T_base
            - 8.5 * NDVI           # vegetation cools
            + 6.2 * NDBI           # built-up heats
            - 4.0 * NDWI           # water cools
            - 5.5 * albedo         # high albedo reflects → cooler
            + 4.8 * impervious     # impervious surface heats
            - 0.008 * elevation    # lapse rate
            + 0.0003 * pop_density # anthropogenic heat
            + 0.3  * road_density  # road heat
            + rng.normal(0, 0.8, n)  # residual noise
        )

        df = pd.DataFrame({
            "lat": lat, "lon": lon,
            "NDVI": NDVI, "NDBI": NDBI, "NDWI": NDWI,
            "albedo": albedo, "impervious": impervious,
            "elevation": elevation, "pop_density": pop_density,
            "road_density": road_density, "LST": LST,
        })
        print(f"[Synthetic] Generated {len(df):,} pixels  |  "
              f"LST range: {LST.min():.1f}–{LST.max():.1f} °C")
        return df


# ────────────────────────────────────────────────────────────────────────────
# 3.  Scenario Data Modifier
# ────────────────────────────────────────────────────────────────────────────
def apply_scenario(df: pd.DataFrame, scenario_name: str) -> pd.DataFrame:
    """Return a modified copy of df with scenario perturbations applied."""
    s = COOLING_SCENARIOS.get(scenario_name, {})
    out = df.copy()
    if "albedo_delta" in s:
        out["albedo"] = np.clip(out["albedo"] + s["albedo_delta"], 0, 1)
    if "ndvi_delta" in s:
        out["NDVI"] = np.clip(out["NDVI"] + s["ndvi_delta"], -1, 1)
    if "ndwi_delta" in s:
        out["NDWI"] = np.clip(out["NDWI"] + s["ndwi_delta"], -1, 1)
    if "impervious_delta" in s:
        out["impervious"] = np.clip(out["impervious"] + s["impervious_delta"], 0, 1)
    return out


# ────────────────────────────────────────────────────────────────────────────
# 4.  Quick test
# ────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    gen = SyntheticDataGenerator(n_pixels=500)
    df  = gen.generate()
    print(df.describe())
    Path("data/synthetic_sample.csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv("data/synthetic_sample.csv", index=False)
    print("Saved → data/synthetic_sample.csv")
