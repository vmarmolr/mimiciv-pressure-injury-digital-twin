from pathlib import Path

# Raíz del proyecto: src/data_paths.py -> parents[0] = src, parents[1] = raíz
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Salidas del proyecto (están en .gitignore)
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# MIMIC-IV: cambia esta ruta a la carpeta que contiene hosp/ e icu/
MIMIC_ROOT = Path("C:/MIMICIV/MIMIC-IV/physionet.org/files/mimiciv/3.1")
HOSP_DIR = MIMIC_ROOT / "hosp"
ICU_DIR = MIMIC_ROOT / "icu"


def check_paths():
    for p in (PROJECT_ROOT, PROCESSED_DIR, MODELS_DIR, HOSP_DIR, ICU_DIR):
        print(f"{'OK     ' if p.exists() else 'MISSING'} {p}")