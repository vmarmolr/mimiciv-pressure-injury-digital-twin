"""Writes the figures of the text that were typed by hand as LaTeX macros (text_numbers.tex) and the
table of comorbidities. Run it from the root of the repository, after the last cells of cohort 05, 06 and 08."""
import json
import pandas as pd
from src.data_paths import DATA_DIR

MEM_NUMBERS = DATA_DIR / 'processed' / 'memory'
COH = DATA_DIR / 'processed' / 'cohort'
DT = DATA_DIR / 'processed' / 'digital_twin'
n = {}   # LaTeX macro name (letters only) -> value; all start with 'Txt' so they do not clash with the other files

def pct(part, total, decimals = 1):
    """Percentage as text, always with the same number of decimals."""
    return f'{100 * part / total:.{decimals}f}'

# --- cohort 04: PIs with a location, and what would be lost without the ICD location ---
pi = pd.read_pickle(COH / '04_pi_table.pkl')
icd = pi.loc[pi['location_source'] == 'icd']
chart = pi.loc[pi['location_source'] == 'chart']
only_icd = set(icd['subject_id']) - set(chart['subject_id'])   # patients without any charted PI
n['TxtPiAdm'] = pi['hadm_id'].nunique()
n['TxtPiPat'] = pi['subject_id'].nunique()
n['TxtIcdPiPct'] = pct(len(icd), len(pi))
n['TxtIcdAdmPct'] = pct(icd['hadm_id'].nunique(), pi['hadm_id'].nunique())
n['TxtIcdPatPct'] = pct(len(only_icd), pi['subject_id'].nunique())   # over all the patients (notebook 04 divides by the charted ones)

# --- cohort 05: comorbidities, before removing the metastatic cancer ---
flags = pd.read_pickle(COH / '05_comorbidity_flags.pkl')
counts = flags.sum().sort_values(ascending = False)
n['TxtComorb'] = len(counts)
for key, flag in [('Hyper', 'hypertension'), ('Sepsis', 'sepsis'), ('Heart', 'congestive_heart_failure'), ('Met', 'metastatic_cancer')]:
    n[f'Txt{key}Pct'] = pct(counts[flag], len(flags), 2)

# --- cohort 06 and 08: values saved by the last cell of each notebook ---
n['TxtDeathThirtyPct'] = pct(pd.read_pickle(COH / '06_cohort_outcomes.pkl')['death_30d'].mean(), 1)
for file in ['06_text_numbers.json', '08_text_numbers.json']:
    with open(COH / file) as f:
        n.update({'Txt' + key: value for key, value in json.load(f).items()})

# --- grid 01: median hours between two records of the same admission ---
final = pd.read_pickle(COH / '09_cohort_final.pkl')
charted = pd.read_csv(COH / '03_pi_chart.csv.gz', usecols = ['hadm_id', 'charttime', 'itemid', 'label'], parse_dates = ['charttime'])
vital = pd.read_csv(COH / '03_vital_chart.csv.gz', usecols = ['hadm_id', 'charttime', 'itemid'], parse_dates = ['charttime'])
records = {
    'Turn': charted.loc[charted['itemid'].isin([224082, 224093])],
    'Braden': charted.loc[charted['label'].str.contains('Braden', case = False, na = False)],
    'Heart': vital.loc[vital['itemid'] == 220045],
}
for key, table in records.items():
    times = (
        table
        .loc[table['hadm_id'].isin(final['hadm_id']), ['hadm_id', 'charttime']]
        .drop_duplicates()
        .sort_values(['hadm_id', 'charttime'])
    )
    hours = times.groupby('hadm_id')['charttime'].diff() / pd.Timedelta('1h')
    n[f'TxtGap{key}'] = f'{hours.median():.1f}'.removesuffix('.0')

# --- digital_twin 01: admissions lost with the cut at day 30, and inputs of every model ---
adm = pd.read_pickle(DT / '01_admission_table.pkl')
n['TxtCutAdm'] = final['hadm_id'].nunique() - adm['hadm_id'].nunique()
n['TxtCutPat'] = final['subject_id'].nunique() - adm['subject_id'].nunique()
with open(DT / '01_twin_columns.json') as f:
    inputs = json.load(f)['model_inputs']
for key, name in [('End', 'death_los'), ('Death', 'death_7d'), ('Sepsis', 'sepsis'), ('Pi', 'pi')]:
    n[f'TxtInputs{key}'] = len(inputs[name])

# --- write the LaTeX macros and the table ---
assert all(k.isalpha() for k in n), 'LaTeX macro names must be letters only'
fmt = lambda v: v if isinstance(v, str) else f'{v:,}'.replace(',', '{,}')
tex = '\n'.join(f'\\newcommand{{\\n{k}}}{{{fmt(v)}}}' for k, v in n.items())
(MEM_NUMBERS / 'text_numbers.tex').write_text(tex + '\n', encoding = 'utf-8')

rows = ['\\begin{tabular}{|l|r|r|}', '\\hline',
        '\\textcolor{darkblueUOC}{Comorbidity} & \\textcolor{darkblueUOC}{n} & \\textcolor{darkblueUOC}{Admissions (\\%)} \\\\ \\hline']
for flag, count in counts.items():
    name = flag.replace('_', '\\_')
    rows.append(f'\\texttt{{{name}}} & {fmt(int(count))} & {pct(count, len(flags), 2)} \\\\ \\hline')
rows.append('\\end{tabular}')
(MEM_NUMBERS / 'tables' / 'cohort_05_comorbidities.tex').write_text('\n'.join(rows) + '\n', encoding = 'utf-8')
