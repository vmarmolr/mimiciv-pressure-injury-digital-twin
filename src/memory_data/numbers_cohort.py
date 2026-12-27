import pandas as pd
from pathlib import Path
from src.data_paths import DATA_DIR, HOSP_DIR

MEM_NUMBERS = DATA_DIR / 'processed' / 'memory'
COH = DATA_DIR / 'processed' / 'cohort'
n = {}   # LaTeX macro name (letters only) -> value

def count(df, key, rows = False):
    n[key + 'Adm'] = df['hadm_id'].nunique()
    if 'subject_id' in df:
        n[key + 'Pat'] = df['subject_id'].nunique()
    if rows:
        n[key + 'Rows'] = len(df)

# --- cohort flow ---
dx = pd.read_csv(HOSP_DIR / 'diagnoses_icd.csv.gz', usecols = ['subject_id', 'hadm_id', 'icd_code', 'icd_version'], dtype = {'icd_code': str})
mask_pi = (((dx['icd_version'] == 9) & dx['icd_code'].str.startswith(('7070', '7072')))
           | ((dx['icd_version'] == 10) & dx['icd_code'].str.startswith('L89')))   # same codes as notebook 02
count(dx.loc[mask_pi], 'PI')

c02 = pd.read_pickle(COH / '02_cohort_icu.pkl');      count(c02, 'ICU')
c03 = pd.read_pickle(COH / '03_cohort_wound.pkl');    count(c03, 'Wound')
c05 = pd.read_pickle(COH / '05_cohort_clin.pkl');     count(c05, 'Final')
c06 = pd.read_pickle(COH / '06_cohort_outcomes.pkl')
assert set(c06['hadm_id']) == set(c05['hadm_id'])
final = set(c06['hadm_id'])
n['NoICUAdm'] = n['PIAdm'] - n['ICUAdm']
n['NoWoundAdm'] = n['ICUAdm'] - n['WoundAdm']
n['MetAdm'] = n['WoundAdm'] - n['FinalAdm']

stays = pd.read_pickle(COH / '02_icu_stays.pkl')
n['ICUStays'] = stays.loc[stays['hadm_id'].isin(final), 'stay_id'].nunique()

# --- outcomes ---
pct = lambda s: round(100 * s.mean(), 1)
n['DeathHosp'] = int(c06['death_hosp'].sum());         n['DeathHospPct'] = pct(c06['death_hosp'])
n['LongLos'] = int((c06['long_los'] == 1).sum());      n['LongLosPct'] = pct(c06['long_los'])   # over the admissions alive at discharge
n['DeathThirty'] = int(c06['death_30d'].sum())

# --- sepsis: ICD flag vs Sepsis-3 ---
n['SepsisICD'] = int(c06['sepsis'].sum());             n['SepsisICDPct'] = pct(c06['sepsis'])
n['SepsisThree'] = int(c06['earliest_sus_infection'].notna().sum())
n['SepsisArrival'] = int(c06['sepsis_on_arrival'].sum())
n['SepsisAcquired'] = int(c06['sepsis_acquired'].sum()); n['SepsisAcquiredPct'] = pct(c06['sepsis_acquired'])
sep_stays = pd.read_pickle(COH / '06_sepsis_stays.pkl')
n['SepsisStays'] = len(sep_stays)

# --- PIs and stages (macro names keep "Ulcers" so TFM.tex does not break) ---
n['UlcersAll'] = len(pd.read_pickle(COH / '04_pi_table.pkl'))
pi06 = pd.read_pickle(COH / '06_pi_table.pkl')
n['Ulcers'] = len(pi06)
n['UlcersChart'] = int((pi06['location_source'] == 'chart').sum())
n['UlcersICD'] = int((pi06['location_source'] == 'icd').sum())
st = pd.read_pickle(COH / '06_pi_stage.pkl')
n['StageRows'] = len(st)
n['UlcersStage'] = st['pi_id'].nunique()
n['StageSmoothed'] = int((st['stage'].astype(str) != st['stage_raw'].astype(str)).sum())

# --- PI selection (notebook 09): PIs with at least one stage ---
c09 = pd.read_pickle(COH / '09_cohort_final.pkl')
pi09 = pd.read_pickle(COH / '09_pi_final.pkl')
st09 = pd.read_pickle(COH / '09_pi_stage_history.pkl')
assert set(c09['hadm_id']) <= final and set(pi09['pi_id']) <= set(pi06['pi_id'])

n['UlcersSel'] = len(pi09)
n['UlcersNoStage'] = len(pi06) - n['UlcersSel']   # PIs without any stage
count(c09, 'Sel')
n['NoSelAdm'] = n['FinalAdm'] - n['SelAdm']
n['NoStageAdm'] = len(set(pi06['hadm_id']) - set(pi09['hadm_id']))   # none of their PIs has a stage
n['StageRowsSel'] = len(st09)
n['DeathHospSel'] = int(c09['death_hosp'].sum());     n['DeathHospSelPct'] = pct(c09['death_hosp'])
n['LongLosSel'] = int((c09['long_los'] == 1).sum());  n['LongLosSelPct'] = pct(c09['long_los'])

# --- long tables, counted on the final cohort (03 tables still hold the metastatic admissions) ---
def csv_count(file, key, cols = ['hadm_id']):
    d = pd.read_csv(COH / file, usecols = cols)
    d = d.loc[d['hadm_id'].isin(final)]
    count(d, key, rows = True)
    return d

csv_count('03_pi_chart.csv.gz', 'PiChart')
csv_count('03_vital_chart.csv.gz', 'Vital')
csv_count('03_care_events.csv.gz', 'Care')
labs = csv_count('07_lab_events.csv.gz', 'Lab', ['hadm_id', 'feature'])
n['LabFeatures'] = labs['feature'].nunique()
vaso = csv_count('08_input_events.csv.gz', 'Vaso', ['hadm_id', 'feature', 'rate'])
n['VasoRateNaN'] = int(vaso['rate'].isna().sum())
n['NorepiPct'] = round(100 * vaso.loc[vaso['feature'] == 'norepinephrine', 'hadm_id'].nunique() / len(final), 1)

# --- mimic-code (notebook 09), counted on the selected admissions ---
sel = set(c09['hadm_id'])
charlson = pd.read_pickle(COH / '09_charlson.pkl')
n['CharlsonMedian'] = charlson['charlson_comorbidity_index'].median()
n['CharlsonQOne'] = charlson['charlson_comorbidity_index'].quantile(.25)
n['CharlsonQThree'] = charlson['charlson_comorbidity_index'].quantile(.75)

sofa = pd.read_pickle(COH / '09_sofa.pkl');            count(sofa, 'Sofa', rows = True)
kdigo = pd.read_pickle(COH / '09_kdigo.pkl')
n['AkiAdmPct'] = round(100 * kdigo.loc[kdigo['aki_stage'] >= 1, 'hadm_id'].nunique() / len(sel), 1)   # any kidney injury
abx = pd.read_pickle(COH / '09_antibiotic.pkl')
n['AbxAdmPct'] = round(100 * abx['hadm_id'].nunique() / len(sel), 1)

vent = pd.read_pickle(COH / '09_ventilation.pkl')
vent_obs = pd.read_pickle(COH / '09_ventilation_obs.pkl')
n['VentPeriods'] = len(vent);  n['VentObsRows'] = len(vent_obs)
n['InvasiveAdmPct'] = round(100 * vent.loc[vent['ventilation_status'] == 'InvasiveVent', 'hadm_id'].nunique() / len(sel), 1)
# periods that end after their last register (they look at the next one): why we use the registers
p = (vent.reset_index(names = 'period')
     .merge(vent_obs[['stay_id', 'charttime', 'ventilation_status']], on = ['stay_id', 'ventilation_status'])
     .loc[lambda x: x['charttime'].between(x['starttime'], x['endtime'])])
last_same = p.groupby('period')['charttime'].max()
n['VentEndsLaterPct'] = round(100 * (vent.loc[last_same.index, 'endtime'] > last_same).mean(), 1)

# --- write the LaTeX macros ---
assert all(k.isalpha() for k in n), 'LaTeX macro names must be letters only'
fmt = lambda v: f'{v:.1f}' if isinstance(v, float) else f'{v:,}'.replace(',', '{,}')
tex = '\n'.join(f'\\newcommand{{\\n{k}}}{{{fmt(v)}}}' for k, v in n.items())
(MEM_NUMBERS / 'cohort_numbers.tex').write_text(tex + '\n', encoding = 'utf-8')
print(pd.Series(n).to_string())