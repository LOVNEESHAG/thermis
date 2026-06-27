"""
THERMIS Configuration
Thermal Heat & Environmental Risk Mapping with Intelligent Systems
Bhartiya Antariksh Hackathon 2026
"""

# ── Study Area ──────────────────────────────────────────────────────────────
CITY_CONFIGS = {
    "Delhi": {
        "bbox": [28.40, 76.84, 28.88, 77.35],   # [lat_min, lon_min, lat_max, lon_max]
        "name": "Delhi NCR",
        "timezone": "Asia/Kolkata",
    },
    "Jaipur": {
        "bbox": [26.75, 75.65, 26.99, 76.00],
        "name": "Jaipur, Rajasthan",
        "timezone": "Asia/Kolkata",
    },
    "Mumbai": {
        "bbox": [18.87, 72.77, 19.27, 72.99],
        "name": "Mumbai Metropolitan",
        "timezone": "Asia/Kolkata",
    },
    "Bengaluru": {
        "bbox": [12.83, 77.46, 13.14, 77.78],
        "name": "Bengaluru",
        "timezone": "Asia/Kolkata",
    },
}

DEFAULT_CITY = "Jaipur"

# ── Satellite / GEE Settings ─────────────────────────────────────────────────
GEE_PROJECT = "thermis-hackathon"          # replace with your GEE project id
LANDSAT_COLLECTION = "LANDSAT/LC09/C02/T1_L2"
SENTINEL_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
START_DATE = "2024-04-01"
END_DATE   = "2024-06-30"
CLOUD_THRESHOLD = 20                        # percent

# ── Feature Bands ────────────────────────────────────────────────────────────
FEATURE_COLS = ["NDVI", "NDBI", "NDWI", "albedo", "impervious",
                "elevation", "pop_density", "road_density"]
TARGET_COL   = "LST"                        # Land Surface Temperature (°C)

# ── UHI Thresholds ───────────────────────────────────────────────────────────
UHI_CLASSES = {
    0: {"label": "Cool",        "lst_range": (None, 35),  "color": "#2196F3"},
    1: {"label": "Moderate",    "lst_range": (35, 40),    "color": "#FFC107"},
    2: {"label": "Hot",         "lst_range": (40, 45),    "color": "#FF5722"},
    3: {"label": "Extreme",     "lst_range": (45, None),  "color": "#B71C1C"},
}

# ── Model Hyperparameters ────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

PINN_PARAMS = {
    "hidden_layers": [128, 64, 32],
    "dropout": 0.2,
    "lr": 1e-3,
    "epochs": 100,
    "batch_size": 256,
    "physics_weight": 0.3,      # weight on energy-balance residual loss
}

CNN_LSTM_PARAMS = {
    "filters": 32,
    "kernel_size": 3,
    "lstm_units": 64,
    "dense_units": 32,
    "dropout": 0.3,
}

# ── Cooling Scenarios ────────────────────────────────────────────────────────
COOLING_SCENARIOS = {
    "cool_roofs": {
        "description": "Increase roof albedo to 0.7 (white/reflective coating)",
        "albedo_delta": +0.30,
        "ndvi_delta":   0.00,
        "cost_per_km2": 1_200_000,   # INR
    },
    "urban_greening": {
        "description": "Plant trees / green corridors → NDVI +0.15",
        "albedo_delta": -0.05,
        "ndvi_delta":   +0.15,
        "cost_per_km2": 2_500_000,
    },
    "water_bodies": {
        "description": "Restore/create water bodies → NDWI +0.10",
        "albedo_delta":  0.00,
        "ndvi_delta":    0.05,
        "ndwi_delta":   +0.10,
        "cost_per_km2": 4_000_000,
    },
    "permeable_pavements": {
        "description": "Replace impervious surfaces with permeable paving",
        "albedo_delta":  +0.10,
        "ndvi_delta":    0.00,
        "impervious_delta": -0.20,
        "cost_per_km2": 3_200_000,
    },
    "combined": {
        "description": "Cool roofs + greening + water bodies combined",
        "albedo_delta":  +0.20,
        "ndvi_delta":    +0.10,
        "ndwi_delta":    +0.05,
        "cost_per_km2":  6_500_000,
    },
}

# ── Output Paths ─────────────────────────────────────────────────────────────
OUTPUT_DIR  = "outputs"
MODEL_DIR   = "models"
DATA_DIR    = "data"
