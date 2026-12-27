import json
import numbers

import numpy as np
import pandas as pd

from src.data_paths import DATA_DIR
from src.python_scripts.twin_functions import true_labels   # the real answer of every task, the same function as digital_twin/02

MEM_NUMBERS = DATA_DIR / 'processed' / 'memory'
DT = DATA_DIR / 'processed' / 'digital_twin'
n = {}   # LaTeX macro name (letters only) -> value

# The tasks of the final twin and their name in the macros (letters only)
TASKS = {
    'end_dies': 'EndDies',               # dies at the end of the stay
    'end_long': 'EndLong',               # alive, stay of 30 days or more
    'y_death_7d': 'DeathSevenD',         # death in the next 7 days
    'y_worse_72h': 'WorseSeventyTwoH',   # the PI worsens in the next 72 h
}

def table_of(task: str) -> str:
    """Give the table of one task: the PI table for the worsening, the admission table for the rest."""
    if task == 'y_worse_72h':
        return 'pi'
    return 'admission'

# --- tables of digital_twin/01 ---
tables = {
    'admission': pd.read_pickle(DT / '01_admission_table.pkl'),   # one row per admission and block
    'pi': pd.read_pickle(DT / '01_pi_table.pkl'),                 # one row per PI and block
}
adm = tables['admission']
pis = tables['pi']
with open(DT / '01_twin_columns.json') as file:
    twin_columns = json.load(file)

# train and test: the test is fold -1, the train has the folds 0, 1, ...
for name, fold_test in [('Train', False), ('Test', True)]:
    adm_part = adm.loc[adm['fold'].eq(-1) == fold_test]
    pi_part = pis.loc[pis['fold'].eq(-1) == fold_test]
    n[f'Twin{name}Pat'] = adm_part['subject_id'].nunique()
    n[f'Twin{name}Adm'] = adm_part['hadm_id'].nunique()
    n[f'Twin{name}Blocks'] = len(adm_part)
    n[f'Twin{name}PIs'] = pi_part['pi_id'].nunique()
n['TwinFolds'] = adm.loc[adm['fold'].ne(-1), 'fold'].nunique()

# blocks of 2 h per admission
blocks_per_adm = adm.groupby('hadm_id').size()
n['BlocksMin'] = int(blocks_per_adm.min())
n['BlocksMedian'] = float(blocks_per_adm.median())
n['BlocksMax'] = int(blocks_per_adm.max())

# inputs of every model
n['InputsEnd'] = len(twin_columns['model_inputs']['death_los'])     # y_end
n['InputsDeathSevenD'] = len(twin_columns['model_inputs']['death_7d'])
n['InputsPI'] = len(twin_columns['model_inputs']['pi'])             # y_worse_72h

# --- share of train blocks with the event (with an answer), as in the pies of digital_twin/02 ---
for task, name in TASKS.items():
    table = tables[table_of(task)]
    y = true_labels(table, task)
    known = table['fold'].ne(-1) & y.notna()
    n[f'Train{name}Pct'] = round(100 * y.loc[known].mean(), 1)

# --- test metrics of digital_twin/02, with the 95 % interval ---
test = pd.read_csv(DT / '02_twin_test_metrics.csv', index_col = 'task')
assert set(test.index) == set(TASKS), set(test.index) ^ set(TASKS)   # the same tasks as the final twin
for task, name in TASKS.items():
    n[f'Test{name}RatePct'] = round(100 * test.loc[task, 'rate'], 1)
    n[f'Test{name}PatientsYes'] = int(test.loc[task, 'patients_yes'])
    for metric, metric_name in [('roc_auc', 'RocAuc'), ('pr_auc', 'PrAuc'), ('brier', 'Brier')]:
        # three decimals, written as text so the format does not change them
        n[f'Test{name}{metric_name}'] = f"{test.loc[task, metric]:.3f}"
        n[f'Test{name}{metric_name}Low'] = f"{test.loc[task, metric + '_low']:.3f}"
        n[f'Test{name}{metric_name}High'] = f"{test.loc[task, metric + '_high']:.3f}"

# --- cross-validation of digital_twin/02: the battles of the models, the screening and the calibration ---
# all the tasks of the cross-validation and their name in the macros (letters only)
CV_TASKS = {
    'end_dies': 'EndDies',
    'end_long': 'EndLong',
    'y_death_7d': 'DeathSevenD',
    'y_sepsis_2h': 'SepsisTwoH',
    'y_sepsis_48h': 'SepsisFortyEightH',
    'y_worse_2h': 'WorseTwoH',
    'y_worse_72h': 'WorseSeventyTwoH',
}
# the models and their name in the macros
MODELS = {
    'clinical': 'Clinical',             # last SOFA or last Braden total
    'gru': 'Gru',
    'logreg': 'Lr',                     # logistic regression, current block only
    'logreg_history': 'LrHist',         # logistic regression with the 24 h means
    'rf': 'Rf',                         # random forest (sepsis, PI, death 7 d)
    'xgb': 'Xgb',                       # XGBoost (sepsis, PI, death 7 d)
}
MIN_DIFF = 0.005   # the rule of digital_twin/02: b helps with +0.005 of roc_auc and 4 of the 5 folds

cv = pd.read_csv(DT / '02_cv_folds.csv')   # one row per model, task and fold
assert set(cv['model']) == set(MODELS), set(cv['model']) ^ set(MODELS)

# mean and standard deviation of every metric of every model and task in the 5 folds (the tables of show_metrics)
METRICS = {
    'rate': 'Rate',                # share of blocks with the event
    'roc_auc': 'RocAuc',
    'pr_auc': 'PrAuc',
    'pr_auc_lift': 'Lift',         # pr_auc / rate
    'brier': 'Brier',
    'brier_skill': 'BrierSkill',   # 1 - brier / brier of always saying the rate
}
summary = cv.groupby(['model', 'task'])[list(METRICS)].agg(['mean', 'std'])
for (model, task), row in summary.iterrows():
    for metric, name in METRICS.items():
        n[f'Cv{MODELS[model]}{CV_TASKS[task]}{name}'] = f"{row[(metric, 'mean')]:.3f}"
        n[f'Cv{MODELS[model]}{CV_TASKS[task]}{name}Std'] = f"{row[(metric, 'std')]:.3f}"

def battle(model_a: str, model_b: str) -> pd.DataFrame:
    """Compare two models fold by fold, as compare_folds and verdict of digital_twin/02 (positive diff = b is better)."""
    a = cv.loc[cv['model'].eq(model_a), ['task', 'fold', 'roc_auc']]
    b = cv.loc[cv['model'].eq(model_b), ['task', 'fold', 'roc_auc']]
    paired = a.merge(b, on = ['task', 'fold'], suffixes = ('_a', '_b'), validate = 'one_to_one')   # only the tasks of both models
    paired['diff'] = paired['roc_auc_b'] - paired['roc_auc_a']
    paired['b_wins'] = paired['diff'] > 0
    result = paired.groupby('task').agg(diff = ('diff', 'mean'), folds_b_wins = ('b_wins', 'sum'))
    helps = result['diff'].ge(MIN_DIFF) & result['folds_b_wins'].ge(4)
    hurts = result['diff'].le(-MIN_DIFF) & result['folds_b_wins'].le(1)
    result['verdict'] = np.select([helps, hurts], ['helps', 'hurts'], default = 'no clear change')
    return result

# (a, b): every new model (b) against the one it has to beat (a)
BATTLES = [
    ('clinical', 'gru'), ('clinical', 'logreg'), ('clinical', 'logreg_history'),
    ('clinical', 'rf'), ('clinical', 'xgb'),
    ('logreg', 'gru'), ('logreg', 'logreg_history'), ('logreg_history', 'gru'),
    ('logreg', 'rf'), ('logreg', 'xgb'),
]
for model_a, model_b in BATTLES:
    for task, row in battle(model_a, model_b).iterrows():
        name = f'Cv{MODELS[model_b]}Vs{MODELS[model_a]}{CV_TASKS[task]}'   # e.g. CvGruVsClinicalEndDies
        n[f'{name}Diff'] = f"{row['diff']:+.3f}"
        n[f'{name}Folds'] = int(row['folds_b_wins'])
        n[f'{name}Verdict'] = row['verdict']

def latex_text(text: str) -> str:
    """Write a text for LaTeX: the special characters escaped and the signs as math."""
    text = (text.replace('\\', '\\textbackslash{}').replace('_', '\\_').replace('%', '\\%')
            .replace('&', '\\&').replace('#', '\\#'))
    return (text.replace('<=', '$\\leq$').replace('>=', '$\\geq$')
            .replace('< ', '$<$ ').replace('> ', '$>$ '))

def latex_reasons(reasons: str) -> str:
    """Write the reasons of the screening for LaTeX, or -- if there are none."""
    if reasons == '':
        return '--'
    return latex_text(reasons)

screening = pd.read_csv(DT / '02_cv_screening.csv', keep_default_na = False)   # an empty reason stays as ''
for _, row in screening.iterrows():
    name = f"Screen{MODELS[row['model']]}{CV_TASKS[row['task']]}"   # e.g. ScreenGruSepsisTwoH
    n[f'{name}Decision'] = row['decision']
    n[f'{name}Reasons'] = latex_reasons(row['reasons'])

calibration = pd.read_csv(DT / '02_cv_calibration.csv', index_col = 'task')
for task, row in calibration.iterrows():
    name = f'Calib{CV_TASKS[task]}'   # e.g. CalibWorseTwoH
    n[f'{name}SlopeBefore'] = f"{row['slope']:.2f}"
    n[f'{name}SlopeAfter'] = f"{row['slope_after']:.2f}"
    n[f'{name}OEBefore'] = f"{row['obs_vs_exp']:.2f}"
    n[f'{name}OEAfter'] = f"{row['obs_vs_exp_after']:.2f}"
    n[f'{name}Corrected'] = 'yes' if row['corrected'] else 'no'
    n[f'{name}BrierFoldsBetter'] = int(row['brier_folds_better'])

# --- energy and emissions of digital_twin/02 (CodeCarbon) ---
emissions = (
    pd.read_csv(DT / '02_emissions.csv')
    .drop_duplicates('project_name', keep = 'last')   # CodeCarbon adds a row every run: we keep the last run of every model
)
n['EmissionsGrams'] = round(1000 * emissions['emissions'].sum(), 1)       # kg of CO2 -> g
n['EnergyWh'] = round(1000 * emissions['energy_consumed'].sum(), 1)       # kWh -> Wh
n['ComputeHours'] = round(emissions['duration'].sum() / 3600, 1)          # seconds -> hours

# --- test patients of digital_twin/03 ---
test_admission = pd.read_pickle(DT / '02_test_admission.pkl')
test_pi = pd.read_pickle(DT / '02_test_pi.pkl')
assert test_admission['hadm_id'].nunique() == n['TwinTestAdm']           # the same test as digital_twin/01
n['TwinTestPIAdm'] = test_pi['hadm_id'].nunique()                        # admissions with rows in the PI table
n['TwinTestNoPIAdm'] = n['TwinTestAdm'] - n['TwinTestPIAdm']             # dropped in digital_twin/03

# --- tables of digital_twin/02 and 03: every CSV of 02_tables and 03_tables becomes a LaTeX tabular ---
# in LaTeX: \twintable{digital_twin_02_gru_vs_lr}, inside a table with its caption
TABLES_TEX = MEM_NUMBERS / 'tables'
TABLES_TEX.mkdir(exist_ok = True)

def latex_cell(value: object) -> str:
    """Write one cell for LaTeX: -- if empty, yes / no, decimals with three digits, text escaped."""
    if pd.isna(value):
        return '--'
    if isinstance(value, (bool, np.bool_)):
        return 'yes' if value else 'no'
    if isinstance(value, numbers.Integral):
        return str(value)
    if isinstance(value, numbers.Real):
        return f'{value:.3f}'
    return latex_text(str(value))

def write_latex_table(table: pd.DataFrame, path) -> None:
    """Write one table as a LaTeX tabular: the header, one row per row of the table."""
    header = ['' if str(column).startswith('Unnamed') else latex_text(str(column)) for column in table.columns]   # an index without name has no header
    lines = ['\\begin{tabular}{' + 'l' * table.shape[1] + '}', '\\hline', ' & '.join(header) + ' \\\\', '\\hline']
    lines += [' & '.join(latex_cell(value) for value in row) + ' \\\\' for row in table.itertuples(index = False)]
    lines += ['\\hline', '\\end{tabular}']
    path.write_text('\n'.join(lines) + '\n', encoding = 'utf-8')

for notebook in ['02', '03']:
    folder = DT / f'{notebook}_tables'
    assert folder.exists(), f'{folder} does not exist: run the last cell of digital_twin/{notebook}'
    for csv in sorted(folder.glob('*.csv')):
        # 'no' stays as text; a column of whole numbers with empty cells stays as whole numbers
        table = pd.read_csv(csv, keep_default_na = False, na_values = [''], dtype_backend = 'numpy_nullable')
        assert len(table) > 0, csv
        write_latex_table(table, TABLES_TEX / f'digital_twin_{notebook}_{csv.stem}.tex')
print('LaTeX tables:', len(list(TABLES_TEX.glob('digital_twin_*.tex'))), 'in', TABLES_TEX)

# --- inputs of every model of digital_twin/01: the rows of the annex table (\label{tab:twincolumns}) ---
# only the rows: the header, the caption and the page breaks are in the longtable of TFM.tex
MODEL_LISTS = ['death_los', 'death_7d', 'sepsis', 'pi']   # the columns of the table: end of the stay, death in 7 days, sepsis, PI
inputs = twin_columns['model_inputs']
all_inputs = list(dict.fromkeys(column for model in MODEL_LISTS for column in inputs[model]))   # every input once, in the order of the lists

rows = []
for column in all_inputs:
    marks = ['x' if column in inputs[model] else '' for model in MODEL_LISTS]
    rows.append('\\texttt{' + latex_text(column) + '} & ' + ' & '.join(marks) + ' \\\\')
(TABLES_TEX / 'digital_twin_01_inputs.tex').write_text('\n'.join(rows) + '\n', encoding = 'utf-8')
print('inputs table:', len(all_inputs), 'columns')
# --- integrated gradients of digital_twin/03: biggest error of the sum in a block, in points of risk (%) ---
ig_errors = pd.read_csv(DT / '03_tables' / 'ig_errors.csv', index_col = 'task')
for task in ['end_dies', 'end_long']:   # the tasks of the GRU
    n[f'TwinIgError{TASKS[task]}'] = f"{100 * ig_errors.loc[task, 'biggest_error']:.3f}"   # text, because fmt leaves only one decimal

# --- figures of digital_twin/02 and 03 (saved by the notebooks in memory/figures) ---
# macro name (letters only) -> file; the path is written from the memory folder: figures/<file>
FIGURES = {
    'TwinClasses': 'digital_twin_02_classes.pdf',                       # pies: yes / no of every task in train
    'TwinCalibration': 'digital_twin_02_calibration.pdf',               # calibration before and after the correction
    'TwinShapDeathSevenD': 'digital_twin_02_shap_y_death_7d.pdf',       # beeswarm of the death in 7 days
    'TwinShapWorseSeventyTwoH': 'digital_twin_02_shap_y_worse_72h.pdf', # beeswarm of the PI worsening
    'TwinPatient': 'digital_twin_03_patient.pdf',                       # risks of one patient block by block
    'TwinIg': 'digital_twin_03_ig.pdf',                                 # integrated gradients of the GRU: heat maps of the same patient
    'TwinGroupDies': 'digital_twin_03_dies_end_dies_y_death_7d.pdf',
    'TwinGroupLongStay': 'digital_twin_03_long_stay_end_long.pdf',
    'TwinGroupPIWorsens': 'digital_twin_03_PI_worsens_y_worse_72h.pdf',
    'TwinGroupLateDeath': 'digital_twin_03_nothing_PI_known_late_end_dies_y_death_7d.pdf',
    'TwinGroupLateLong': 'digital_twin_03_nothing_PI_known_late_end_long.pdf',
    'TwinGroupLateWorse': 'digital_twin_03_nothing_PI_known_late_y_worse_72h.pdf',
    'TwinGroupEarlyDeath': 'digital_twin_03_nothing_PI_known_early_end_dies_y_death_7d.pdf',
    'TwinGroupEarlyLong': 'digital_twin_03_nothing_PI_known_early_end_long.pdf',
    'TwinGroupEarlyWorse': 'digital_twin_03_nothing_PI_known_early_y_worse_72h.pdf',
}
missing = [file for file in FIGURES.values() if not (MEM_NUMBERS / 'figures' / file).exists()]
if missing:
    print('missing figures (run digital_twin/02 and 03 again):', missing)

# --- write the LaTeX macros ---
assert all(k.isalpha() for k in n), 'LaTeX macro names must be letters only'
assert all(k.isalpha() for k in FIGURES), 'LaTeX macro names must be letters only'

def fmt(value: object) -> str:
    """Write one value for LaTeX: text as it is, decimals with one digit, integers with a thousands separator."""
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return f'{value:.1f}'
    return f'{value:,}'.replace(',', '{,}')

tex = '\n'.join(f'\\newcommand{{\\n{k}}}{{{fmt(v)}}}' for k, v in n.items())
# one macro per figure, e.g. \includegraphics{\figTwinCalibration}
tex = tex + '\n' + '\n'.join(f'\\newcommand{{\\fig{k}}}{{figures/{file}}}' for k, file in FIGURES.items())
(MEM_NUMBERS / 'digital_twin_numbers.tex').write_text(tex + '\n', encoding = 'utf-8')
print(pd.Series(n).to_string())