# MIMIC-IV pressure injury digital twin

Patient digital twin for pressure injuries (PI) in the ICU, built from MIMIC-IV. Every 2 hours, the twin receives a new block of the patient and predicts:

| Task | What it predicts | Model |
|---|---|---|
| `end_dies` | The patient dies at the end of the stay | GRU |
| `end_long` | The patient is alive at the end, with a stay of 30 days or more | GRU |
| `y_death_7d` | Death in the next 7 days | Logistic regression |
| `y_worse_72h` | The PI worsens in the next 72 h | Logistic regression |

It also answers what-if questions ("what happens to the risks if the SOFA score goes up?") without changing the patient, for the whole patient and for one PI.

This repository is the code of my Master's Thesis (Master's Degree in Data Science, Universitat Oberta de Catalunya).

## Data

The project uses [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) and concepts of [mimic-code](https://github.com/MIT-LCP/mimic-code) (SOFA, Sepsis-3, KDIGO, vasopressors). **MIMIC-IV data cannot be shared**: to run the notebooks you need your own credentialed access on PhysioNet. The folder `data/` is not in the repository.

## Structure

```
notebooks/
  cohort/          01-09: from MIMIC-IV to the cohort of ICU admissions with a PI
  grid/            01-03: one row per admission and block of 2 h (static, longitudinal, state of the PIs)
  digital_twin/    01 tables and folds, 02 models, 03 the twin of a patient
src/
  data_paths.py              paths of the project and of MIMIC-IV
  python_scripts/
    aux_mimic_code.py        mimic-code concepts with DuckDB
    twin_functions.py        functions of digital_twin/02, used by the twin (TwinNet, predict_twin...)
  memory_data/               scripts that write the numbers of the Master's Thesis as LaTeX macros
data/                        (not included) outputs of the notebooks
models/                      (not included) the final model, pi_twin_model.joblib
```

## How to run

1. Install the dependencies:
   ```
   pip install pandas numpy duckdb scikit-learn xgboost torch shap codecarbon matplotlib joblib
   ```
2. Change `MIMIC_ROOT` in `src/data_paths.py` to the folder that contains `hosp/` and `icu/`.
3. Run the notebooks in order: `cohort` 01-09, `grid` 01-03 and `digital_twin` 01-03. Each one reads the tables saved by the previous ones in `data/processed/`.

The split, the folds and all the models use the seed 25.

## Method in short

- **Cohort**: ICU admissions with at least one PI with a location and a stage.
- **Grid**: every admission is cut into blocks of 2 h, up to day 30, with vital signs, labs, treatments, Braden subscales and the state of every PI.
- **Models**: train / test split by patient (80 / 20), 5-fold cross-validation by patient. Every model is compared with the clinical score that is used today (last SOFA or last Braden total). A model only replaces another one if it adds at least 0.005 of ROC AUC in 4 of the 5 folds. Calibration is checked and corrected out of fold.
- **Twin**: a Python class that keeps the blocks of one patient and predicts after every new block, with the what-if on a copy of the last block.

The sepsis (next block and next 48 h) and the worsening of the PI in the next block were tried and left out: too few events, or probabilities that could not be calibrated.

## Limitations

One hospital and no external validation. The events are rare, so the twin ranks patients better than chance but its probabilities move little away from the rate: it is a proof of concept, not a clinical tool.
