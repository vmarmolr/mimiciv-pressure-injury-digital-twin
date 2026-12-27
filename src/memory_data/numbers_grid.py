import pandas as pd
from pathlib import Path
from src.data_paths import DATA_DIR

MEM_NUMBERS = DATA_DIR / 'processed' / 'memory'
GRID = DATA_DIR / 'processed' / 'grid'
n = {}   # LaTeX macro name (letters only) -> value; all start with 'Grid' so they do not clash with cohort_numbers.tex

pct = lambda s: round(100 * s.mean(), 1)
q = lambda s, p: round(float(s.quantile(p)), 1)

# --- static table (notebook 01) ---
static = pd.read_pickle(GRID / '01_twin_static.pkl')
n['GridAdm'] = static['hadm_id'].nunique()
n['GridPat'] = static['subject_id'].nunique()
n['GridStaticVars'] = static.shape[1] - 2                       # without hadm_id, subject_id
n['GridAgeMedian'] = q(static['age'], .5)
n['GridAgeQOne'] = q(static['age'], .25);  n['GridAgeQThree'] = q(static['age'], .75)
n['GridFemalePct'] = pct(static['gender'] == 'F')
n['GridCharlsonMedian'] = q(static['charlson_comorbidity_index'], .5)
n['GridCharlsonQOne'] = q(static['charlson_comorbidity_index'], .25);  n['GridCharlsonQThree'] = q(static['charlson_comorbidity_index'], .75)

# --- block grid (notebooks 01-02) ---
grid = pd.read_pickle(GRID / '02_twin_grid.pkl')
assert set(grid['hadm_id']) == set(static['hadm_id'])
icu = grid.loc[grid['block_type'] == 'icu']
n['GridBlocks'] = len(grid)
n['GridCols'] = grid.shape[1]
n['GridBlocksICU'] = len(icu)
n['GridBlockHours'] = int((icu['block_end'] - icu['block_start']).mode()[0].total_seconds() // 3600)
per_adm = icu.groupby('hadm_id').size()
n['GridBlocksAdmMedian'] = q(per_adm, .5)
n['GridBlocksAdmQOne'] = q(per_adm, .25);  n['GridBlocksAdmQThree'] = q(per_adm, .75)
n['GridBlocksAdmMax'] = int(per_adm.max())

# features by group: each '_missing' column is one feature, in notebook order vitals, braden, labs, care, mimic-code
miss = [c[:-8] for c in grid if c.endswith('_missing')]
b, l, c, m = miss.index('braden_activity'), miss.index('albumin'), miss.index('activity'), miss.index('aki_stage')
groups = {'Vital': miss[:b], 'Braden': miss[b:l], 'Lab': miss[l:c], 'Care': miss[c:m], 'Mimic': miss[m:]}
for g, feats in groups.items():
    n['Grid' + g + 'Vars'] = len(feats)
    n['Grid' + g + 'MissPct'] = round(100 * icu[[f + '_missing' for f in feats]].to_numpy().mean(), 1)   # ICU blocks with no value yet
vaso = [c for c in grid if c.startswith('on_') and c != 'on_antibiotic']
n['GridVasoVars'] = len(vaso)
n['GridDynVars'] = grid.shape[1] - 8          # without subject_id, hadm_id, block, block_type, t_hours, block_start, block_end, in_icu
n['GridVasoBlocksPct'] = pct(icu['n_vasopressors'] > 0)
n['GridVasoAdmPct'] = pct(icu.groupby('hadm_id')['n_vasopressors'].max() > 0)
n['GridReposBlocksPct'] = pct(icu['n_repositioning'] > 0)

# --- mimic-code features and antibiotics (notebook 02) ---
n['GridSofaMedian'] = q(icu['sofa_24hours_last'], .5)
n['GridSofaQOne'] = q(icu['sofa_24hours_last'], .25);  n['GridSofaQThree'] = q(icu['sofa_24hours_last'], .75)
n['GridAkiBlocksPct'] = pct(icu['aki_stage_last'] >= 1)                     # ICU blocks with kidney injury
n['GridInvasiveBlocksPct'] = pct(icu['vent_status_last'] == 'InvasiveVent')
n['GridInvasiveAdmPct'] = pct(icu.groupby('hadm_id')['vent_status_last'].apply(lambda s: (s == 'InvasiveVent').any()))
n['GridAbxBlocksPct'] = pct(grid['on_antibiotic'] == 1)
n['GridAbxAdmPct'] = pct(grid.groupby('hadm_id')['on_antibiotic'].max() == 1)

# --- admission outcomes (notebook 03) ---
out = pd.read_pickle(GRID / '03_twin_outcomes.pkl')
state = pd.read_pickle(GRID / '03_twin_admission_state.pkl')
assert len(state) == len(grid)
n['GridDeath'] = int(out['death_in_grid'].sum());   n['GridDeathPct'] = pct(out['death_in_grid'])
per_adm_state = state.groupby('hadm_id')[['sepsis', 'death']].max()
n['GridSepsisAdm'] = int(per_adm_state['sepsis'].sum());  n['GridSepsisAdmPct'] = pct(per_adm_state['sepsis'])
first_sep = state.loc[state['sepsis'] == 1].groupby('hadm_id')['block'].min()
n['GridSepsisBeforeICU'] = int((first_sep <= 0).sum())     # already septic in the pre-ICU or first ICU block
n['GridSepsisBlocksPct'] = pct(state['sepsis'] == 1)

# --- PIs (notebook 03); macro names keep "Ulcer" so TFM.tex does not break ---
pi_out = pd.read_pickle(GRID / '03_twin_pi_outcome.pkl')
pi_state = pd.read_pickle(GRID / '03_twin_pi_state.pkl')
n['GridUlcers'] = len(pi_out)
n['GridUlcersAdmMedian'] = q(pi_out.groupby('hadm_id').size(), .5)
n['GridAssessMedian'] = q(pi_out['n_assessments'], .5)
n['GridAssessQOne'] = q(pi_out['n_assessments'], .25);  n['GridAssessQThree'] = q(pi_out['n_assessments'], .75)
for k, v in pi_out['stay_outcome'].value_counts().items():     # stable, obscured, revealed, worsened, not_evaluable
    key = 'GridUlcer' + k.title().replace('_', '')
    n[key] = int(v);  n[key + 'Pct'] = round(100 * v / len(pi_out), 1)
n['GridUlcerBlocks'] = len(pi_state)
n['GridStageKnownPct'] = pct(pi_state['stage_known'])
n['GridAssessedBlocks'] = int(pi_state['assessed_in_block'].sum())
tr = pi_state['next_change'].value_counts()                     # PI-blocks labelled with the change to the next assessment, not assessment pairs
n['GridTransitions'] = int(tr.sum())
for k, v in tr.items():
    n['GridTrans' + k.title()] = int(v)
n['GridTransChangePct'] = round(100 * (tr.sum() - tr.get('stable', 0)) / tr.sum(), 1)

# --- write the LaTeX macros ---
assert all(k.isalpha() for k in n), 'LaTeX macro names must be letters only'
fmt = lambda v: f'{v:.1f}' if isinstance(v, float) else f'{v:,}'.replace(',', '{,}')
tex = '\n'.join(f'\\newcommand{{\\n{k}}}{{{fmt(v)}}}' for k, v in n.items())
(MEM_NUMBERS / 'grid_numbers.tex').write_text(tex + '\n', encoding = 'utf-8')
print(pd.Series(n).to_string())