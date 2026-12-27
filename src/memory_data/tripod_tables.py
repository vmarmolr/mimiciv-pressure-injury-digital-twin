"""TRIPOD+AI tables for the Master's Thesis: train vs test patients (item 20b) and logistic regression coefficients (item 22).

Run from the root of the repository, after digital_twin/02:
    python -m src.memory_data.tripod_tables
It writes three LaTeX tables in data/processed/memory/tables/.
"""
import joblib
import numpy as np
import pandas as pd

from src.data_paths import DATA_DIR, MODELS_DIR
from src.python_scripts.twin_functions import TwinNet  # noqa: F401  needed so joblib can load the GRU of the bundle

DT_DIR = DATA_DIR / 'processed' / 'digital_twin'
TABLES_DIR = DATA_DIR / 'processed' / 'memory' / 'tables'
MISSING_COLS = {'SOFA': 'sofa_24hours_missing', 'Albumin': 'albumin_missing', 'Ventilation status': 'vent_status_missing'}
LR_TARGETS = {'y_death_7d': 'death in 7 days', 'y_worse_72h': 'worsening of the PI in 72 hours'}


def tex(text: str) -> str:
    """Escape the characters that LaTeX reads as commands."""
    return str(text).replace('\\', '\\textbackslash{}').replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')


def median_iqr(values: pd.Series) -> str:
    """Median [first quartile-third quartile], with one decimal."""
    q1, q2, q3 = values.quantile([0.25, 0.5, 0.75])
    return f'{q2:.1f} [{q1:.1f}--{q3:.1f}]'


def count_pct(flags: pd.Series) -> str:
    """Number of rows with 1 (or True) and its percentage."""
    return f'{int(flags.sum()):,} ({100 * flags.mean():.1f}\\%)'


def describe(blocks: pd.DataFrame, pis: pd.DataFrame) -> dict[str, str]:
    """Characteristics of one split: blocks of the admission table and blocks of the PI table."""
    # One row per admission: the static values are the same in every block, the outcomes are 1 if any block has them
    admissions = (
        blocks
        .groupby('hadm_id')
        .agg(age = ('age', 'first'),
             male = ('male', 'first'),
             race_group = ('race_group', 'first'),
             charlson = ('charlson_comorbidity_index', 'first'),
             renal_disease = ('renal_disease', 'first'),
             malignancy = ('malignancy', 'first'),
             dies = ('y_end', lambda y: y.eq(0).any()),    # y_end: 0 dies, 1 alive < 30 days, 2 alive >= 30 days
             long_stay = ('y_end', lambda y: y.eq(2).any()),
             death_7d = ('y_death_7d', lambda y: y.eq(1).any()),
             n_blocks = ('block', 'size'))
    )
    pi_worsens = pis.groupby('pi_id')['y_worse_72h'].apply(lambda y: y.eq(1).any())

    row = {
        'Patients': f"{blocks['subject_id'].nunique():,}",
        'Admissions': f'{len(admissions):,}',
        'Blocks of 2 h': f'{len(blocks):,}',
        'Age, years': median_iqr(admissions['age']),
        'Male': count_pct(admissions['male'].eq(1)),
    }
    for race, flags in pd.get_dummies(admissions['race_group']).items():
        row[f'Race: {race}'] = count_pct(flags)
    row['Charlson comorbidity index'] = median_iqr(admissions['charlson'])
    row['Renal disease'] = count_pct(admissions['renal_disease'].eq(1))
    row['Malignancy'] = count_pct(admissions['malignancy'].eq(1))
    row['Follow-up, hours'] = median_iqr(2 * admissions['n_blocks'])
    row['In-hospital death (admissions)'] = count_pct(admissions['dies'])
    row['Long stay (admissions)'] = count_pct(admissions['long_stay'])
    row['Death in 7 days, any block (admissions)'] = count_pct(admissions['death_7d'])
    row['PIs'] = f'{len(pi_worsens):,}'
    row['PI worsening in 72 h (PIs)'] = count_pct(pi_worsens)
    for name, column in MISSING_COLS.items():
        row[f'{name} missing (blocks)'] = count_pct(blocks[column].eq(1))
    return row


def train_test_table(admission_table: pd.DataFrame, twin_table: pd.DataFrame, pi_table: pd.DataFrame) -> str:
    """LaTeX table of the train and test patients, side by side."""
    # Sex, race and two comorbidities are in the twin table, one value per admission (as in digital_twin/02)
    # Only the columns that the admission table does not have yet, so the merge does not create _x and _y copies
    new_cols = [col for col in ['gender', 'race_group', 'renal_disease', 'malignancy'] if col not in admission_table.columns]
    info = (
        twin_table[['hadm_id'] + new_cols]
        .drop_duplicates('hadm_id')
    )
    blocks = admission_table.merge(info, on = 'hadm_id', how = 'left', validate = 'many_to_one')
    blocks['male'] = blocks['gender'].eq('M').astype(float)
    assert blocks['split'].isin(['train', 'test']).all()

    columns = {split: describe(blocks[blocks['split'].eq(split)], pi_table[pi_table['split'].eq(split)])
               for split in ['train', 'test']}
    none = '0 (0.0\\%)'   # A race group that has no test admission
    lines = [f"{tex(name)} & {columns['train'][name]} & {columns['test'].get(name, none)} \\\\"
             for name in columns['train']]
    return '\n'.join([
        '\\begin{tabular}{lrr}', '\\hline',
        'Characteristic & Train & Test \\\\', '\\hline',
        *lines,
        '\\hline', '\\end{tabular}', ''])


def coefficient_table(part: dict, target: str) -> str:
    """LaTeX longtable with the intercept and the coefficient of every input of one logistic regression."""
    assert part['kind'] == 'logreg', target
    assert all(calibrator is None for calibrator in part['calibrators'].values()), target   # No correction: the formula is the whole model
    imputer, scaler = part['preprocess'][0], part['preprocess'][1]   # make_pipeline(SimpleImputer, StandardScaler) of digital_twin/02
    model = part['model']

    table = pd.DataFrame({
        'median': imputer.statistics_,
        'mean': scaler.mean_,
        'sd': scaler.scale_,
        'coefficient': model.coef_[0],
    }, index = part['columns'])
    # r['median'], not r.median: a row of pandas already has a method called median
    lines = [f"{tex(column)} & {r['median']:.4g} & {r['mean']:.4g} & {r['sd']:.4g} & {r['coefficient']:.4f} \\\\"
             for column, r in table.iterrows()]

    caption = (f'Logistic regression of {LR_TARGETS[target]} (\\texttt{{{tex(target)}}}). '
               f'Every input $x_j$ is filled with its median when missing, scaled as $z_j = (x_j - \\mathrm{{mean}}_j)/\\mathrm{{SD}}_j$ '
               f'and cut at $\\pm${part["clip"]}; the probability is $p = 1/(1 + e^{{-(\\beta_0 + \\sum_j \\beta_j z_j)}})$, '
               f'with $\\beta_0 = {model.intercept_[0]:.4f}$.')
    return '\n'.join([
        '\\begin{longtable}{lrrrr}',
        f'\\caption{{{caption}}}\\label{{tab:lr{target.replace("_", "")}}}\\\\',
        '\\hline', 'Input & Median & Mean & SD & $\\beta_j$ \\\\', '\\hline', '\\endfirsthead',
        '\\hline', 'Input & Median & Mean & SD & $\\beta_j$ \\\\', '\\hline', '\\endhead',
        '\\hline', '\\endfoot',
        *lines,
        '\\end{longtable}', ''])


admission_table = pd.read_pickle(DT_DIR / '01_admission_table.pkl')
pi_table = pd.read_pickle(DT_DIR / '01_pi_table.pkl')
twin_table = pd.read_pickle(DT_DIR / '01_twin_table.pkl')
bundle = joblib.load(MODELS_DIR / 'pi_twin_model.joblib')

TABLES_DIR.mkdir(parents = True, exist_ok = True)
(TABLES_DIR / 'tripod_train_test.tex').write_text(train_test_table(admission_table, twin_table, pi_table), encoding = 'utf-8')
for target in LR_TARGETS:
    (TABLES_DIR / f'tripod_lr_{target}.tex').write_text(coefficient_table(bundle['parts'][target], target), encoding = 'utf-8')
print('Saved in', TABLES_DIR)
print(np.round(bundle['parts']['y_death_7d']['model'].coef_[0][:5], 4))   # First coefficients, to compare with the table
