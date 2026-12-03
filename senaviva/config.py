"""Rutas y ajustes. Todo es relativo a la carpeta del proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datos'
MODELS = ROOT / 'modelos'
ASL_DIR = MODELS / 'asl'

HOLD_SECONDS = 0.8        # mantener una seña fija para confirmarla
RELEASE_SECONDS = 0.35    # soltar la seña antes de poder repetirla
DROPOUT_SECONDS = 0.30    # pérdidas breves de detección toleradas
MIN_SAMPLES = 3           # ejemplos mínimos para activar una seña propia
SAMPLES_PER_SIGN = 5
