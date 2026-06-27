# 🌡 THERMIS
**Thermal Heat & Environmental Risk Mapping with Intelligent Systems**
*Bhartiya Antariksh Hackathon 2026*

---

## 🚀 Quick Start (3 steps)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline (demo mode — no API keys needed)
python main.py

# 3. Launch the web dashboard
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

---

## 📁 Project Structure

```
thermis/
├── config.py           # All settings — city bboxes, thresholds, scenarios
├── data_ingestion.py   # GEE connector + physics-guided synthetic generator
├── models.py           # XGBoost+SHAP, PINN, HotspotClassifier
├── optimizer.py        # Cooling scenario simulator & ranker
├── main.py             # CLI pipeline runner
├── requirements.txt
├── dashboard/
│   └── app.py          # Streamlit web dashboard
└── outputs/            # Auto-generated maps, CSVs, JSON summary
```

---

## 🏙 Supported Cities

| City       | Bounding Box |
|------------|-------------|
| **Jaipur** (default) | 26.75–26.99°N, 75.65–76.00°E |
| Delhi      | 28.40–28.88°N, 76.84–77.35°E |
| Mumbai     | 18.87–19.27°N, 72.77–72.99°E |
| Bengaluru  | 12.83–13.14°N, 77.46–77.78°E |

```bash
python main.py --city Delhi
python main.py --city Mumbai --pixels 8000
```

---

## 🛰 Real Satellite Data (GEE)

```bash
# Authenticate once
earthengine authenticate

# Run with real Landsat-9 / Sentinel-2 data
python main.py --city Jaipur --gee
```

Requires a Google Earth Engine account (free for research).

---

## 🧠 AI/ML Architecture

| Module | Technology | Purpose |
|--------|-----------|---------|
| LST Prediction | **XGBoost + SHAP** | Quantify heat drivers (R²≈0.97) |
| Physics-Aware | **PINN (PyTorch)** | Energy-balance constrained prediction |
| Classification | **Threshold Classifier** | UHI severity: Cool/Moderate/Hot/Extreme |
| Optimization | **Scenario Simulator** | ROI-ranked cooling interventions |

### Physics Loss (Energy Balance)
```
L = MSE(y_pred, y_true) + λ · L_physics
L_physics: energy balance residual (Q* = QH + QE + QG)
```

---

## 🌿 Cooling Scenarios

| Scenario | Mechanism | Cost/km² (INR) |
|----------|-----------|----------------|
| Cool Roofs | Albedo +0.30 | ₹12,00,000 |
| Urban Greening | NDVI +0.15 | ₹25,00,000 |
| Water Bodies | NDWI +0.10 | ₹40,00,000 |
| Permeable Pavements | Impervious −0.20 | ₹32,00,000 |
| Combined | All of the above | ₹65,00,000 |

---

## 📊 Outputs

All saved to `outputs/`:

| File | Description |
|------|-------------|
| `lst_map.png` | Land Surface Temperature map |
| `uhi_map.png` | UHI intensity (ΔT from mean) |
| `hotspot_classes.png` | Severity classification map |
| `hotspot_proba.png` | Probability heat map |
| `shap_importance.png` | Feature importance (SHAP) |
| `scenario_comparison.png` | Cooling & ROI bar charts |
| `scenario_ranking.csv` | Ranked intervention table |
| `priority_zones.csv` | Top 20 intervention zones |
| `results_summary.json` | Pipeline metrics & metadata |

---

## 🏆 Hackathon Alignment

**Problem Statement:** Geospatial AI/ML + physics-informed decision-making for urban heat stress hotspot identification, driver quantification, and optimised cooling interventions.

| Requirement | THERMIS Feature |
|-------------|----------------|
| Geospatial AI/ML | XGBoost, PINN, satellite indices |
| Physics-informed | Energy-balance loss term in PINN |
| Hotspot identification | UHI classifier (4 severity classes) |
| Quantify heat drivers | SHAP feature importance |
| Scenario-based cooling | 5 intervention scenarios with ROI |
| ISRO-relevant | GEE connector for ISRO/Landsat data |

---

## 👥 Team

THERMIS — Bhartiya Antariksh Hackathon 2026
