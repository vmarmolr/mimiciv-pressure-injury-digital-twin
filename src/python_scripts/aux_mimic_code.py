from pathlib import Path
import duckdb
import pandas as pd
from src.data_paths import HOSP_DIR, ICU_DIR, DATA_DIR

CONCEPTS = Path('C:/MIMICIV/MIMIC-IV/mimic-code/mimic-iv/concepts_duckdb')
DB = Path('C:/MIMICIV/mimiciv-chronic-wounds-digital-twin/data/processed/cohort/mimic4_cohort.duckdb')
DB.parent.mkdir(parents = True, exist_ok = True)

# patients of the cohort: only their rows are copied (much smaller and faster)
cohort = pd.read_pickle(DATA_DIR / 'processed' / 'cohort' / '05_cohort_clin.pkl')
subjects = pd.DataFrame({'subject_id': cohort['subject_id'].unique()})

con = duckdb.connect(str(DB))
con.register('cohort_subjects', subjects)
for schema in ['mimiciv_hosp', 'mimiciv_icu', 'mimiciv_derived']:
    con.execute(f'CREATE SCHEMA IF NOT EXISTS {schema}')

# raw tables needed by sofa and suspicion_of_infection
RAW = {
    'mimiciv_hosp': (HOSP_DIR, ['labevents', 'microbiologyevents', 'prescriptions', 'admissions', 'patients']),
    'mimiciv_icu': (ICU_DIR, ['icustays', 'chartevents', 'inputevents', 'outputevents']),
}
for schema, (folder, tables) in RAW.items():
    for t in tables:
        print('loading', schema, t)
        con.execute(f"""
            CREATE OR REPLACE TABLE {schema}.{t} AS
            SELECT * FROM read_csv_auto('{(folder / f'{t}.csv.gz').as_posix()}', sample_size = -1)
            WHERE subject_id IN (SELECT subject_id FROM cohort_subjects)
        """)

# derived concepts, in dependency order
ORDER = [
    'icustay_times', 'icustay_hourly', 'weight_durations',
    'bg', 'vitalsign', 'gcs', 'chemistry', 'complete_blood_count', 'enzyme',
    'urine_output', 'urine_output_rate', 'ventilator_setting', 'oxygen_delivery', 'ventilation',
    'norepinephrine', 'epinephrine', 'dopamine', 'dobutamine', 'antibiotic',
    'sofa', 'suspicion_of_infection', 'sepsis3',
]
for name in ORDER:
    files = list(CONCEPTS.rglob(f'{name}.sql'))
    assert len(files) == 1, f'{name}: {files}'   # the folder layout may differ between versions
    sql = files[0].read_text(encoding = 'utf-8')
    if 'CREATE TABLE' not in sql.upper():          # some versions only have the SELECT
        sql = f'CREATE OR REPLACE TABLE mimiciv_derived.{name} AS {sql}'
    print('building', name)
    con.execute(sql)

sepsis3 = con.execute('SELECT * FROM mimiciv_derived.sepsis3').df()
sepsis3.to_pickle(DB.parent / 'sepsis3.pkl')
print(sepsis3.shape, sepsis3['sepsis3'].mean())
con.close()