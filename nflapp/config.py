"""Rutas y constantes del proyecto (todo relativo a la raiz del repo)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIRST_SEASON = 2012          # play-by-play estable y EPA disponible desde aqui
CURRENT_SEASON = 2026
