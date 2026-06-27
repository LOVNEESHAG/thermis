#!/bin/bash
# THERMIS Setup & Run Script for Linux/Mac

echo "============================================"
echo "  THERMIS - Urban Heat Mitigation AI"
echo "  Bhartiya Antariksh Hackathon 2026"
echo "============================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Please install Python 3.9+"
    exit 1
fi

echo "[1/3] Installing dependencies..."
pip3 install -r requirements.txt

echo ""
echo "[2/3] Running pipeline (synthetic demo)..."
python3 main.py --city Jaipur --pixels 3000

echo ""
echo "[3/3] Launching Streamlit dashboard..."
echo "Open your browser at: http://localhost:8501"
streamlit run dashboard/app.py
