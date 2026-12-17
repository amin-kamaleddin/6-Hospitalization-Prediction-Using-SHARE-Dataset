"""Pre-specified cross-wave, baseline-only feature families for decision-support research.

All feature construction is independent of the future outcomes, uses only fields
available in both predictor waves, and preserves derived differences that may
legitimately be negative. Feature-set selection is restricted to W5 development.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .clinical_stats import make_features, LABELS as CORE_LABELS

CORE = list(CORE_LABELS)
FAMILIES = {
 'Utilization depth': ['prior_admission_count','prior_inpatient_nights','mean_nights_per_admission'],
 'Physiological reserve': ['grip_strength','grip_asymmetry','recall_loss','symptom_fatigue','symptom_dizziness','fear_of_falling','pain_severity','recent_weight_loss','difficulty_getting_up','difficulty_walking_100m'],
 'Multimorbidity phenotype': ['medication_class_count','prior_stroke','prior_heart_attack','prior_diabetes','prior_lung_disease','prior_cancer','prior_dementia','prior_hip_fracture'],
 'Social and financial vulnerability': ['quality_of_life','financial_strain','financial_shock_constraint','living_with_others','children_count','education_years','internet_use','household_wealth_signed_log'],
 'Non-obvious discordance and interactions': ['hidden_functional_need','symptom_health_discordance','mobility_alone_interaction','falls_alone_interaction','cognitive_alone_interaction','multimorbidity_function_interaction'],
 'Health behaviors': ['vigorous_inactivity','moderate_inactivity','regular_cognitive_games','regular_reading','sleep_medication','depression_medication'],
}
SETS = {
 '00_Clinical_core': CORE,
 '01_Core_plus_utilization': CORE+FAMILIES['Utilization depth'],
 '02_Core_plus_reserve': CORE+FAMILIES['Physiological reserve'],
 '03_Core_plus_phenotype': CORE+FAMILIES['Multimorbidity phenotype'],
 '04_Core_plus_social': CORE+FAMILIES['Social and financial vulnerability'],
 '05_Core_plus_discordance': CORE+FAMILIES['Non-obvious discordance and interactions'],
 '06_Core_plus_behaviors': CORE+FAMILIES['Health behaviors'],
 '07_Core_plus_utilization_reserve': CORE+FAMILIES['Utilization depth']+FAMILIES['Physiological reserve'],
 '08_All_candidate_families': CORE+[f for v in FAMILIES.values() for f in v],
}
# Development-only, second-stage combinations. These were proposed after the
# first family screen; they are exploratory, and both evaluation cohorts remain untouched.
SECOND_STAGE={
 '00_Clinical_core': SETS['00_Clinical_core'],
 '03_Core_plus_phenotype': SETS['03_Core_plus_phenotype'],
 '04_Core_plus_social': SETS['04_Core_plus_social'],
 '08_All_candidate_families': SETS['08_All_candidate_families'],
 '09_Core_phenotype_social': CORE+FAMILIES['Multimorbidity phenotype']+FAMILIES['Social and financial vulnerability'],
 '10_Core_phenotype_social_reserve': CORE+FAMILIES['Multimorbidity phenotype']+FAMILIES['Social and financial vulnerability']+FAMILIES['Physiological reserve'],
 '11_Core_phenotype_social_utilization': CORE+FAMILIES['Multimorbidity phenotype']+FAMILIES['Social and financial vulnerability']+FAMILIES['Utilization depth'],
}

LABELS={**CORE_LABELS,
 'prior_admission_count':'Number of preceding-year hospital stays (log1p)',
 'prior_inpatient_nights':'Preceding-year inpatient nights (log1p)',
 'mean_nights_per_admission':'Previous inpatient nights per stay (log1p)',
 'grip_strength':'Maximum handgrip strength, kg',
 'grip_asymmetry':'Between-hand grip difference, kg',
 'recall_loss':'Immediate minus delayed word recall',
 'symptom_fatigue':'Reported fatigue','symptom_dizziness':'Dizziness or fainting',
 'fear_of_falling':'Fear of falling','pain_severity':'Pain severity category',
 'recent_weight_loss':'Reported weight loss in prior year',
 'difficulty_getting_up':'Difficulty rising from chair',
 'difficulty_walking_100m':'Difficulty walking 100 metres',
 'medication_class_count':'Number of medication indications (survey list)',
 'prior_stroke':'Stroke diagnosis','prior_heart_attack':'Heart attack diagnosis',
 'prior_diabetes':'Diabetes diagnosis','prior_lung_disease':'Chronic lung disease',
 'prior_cancer':'Cancer diagnosis','prior_dementia':'Dementia diagnosis',
 'prior_hip_fracture':'Hip fracture history',
 'quality_of_life':'CASP quality-of-life score',
 'financial_strain':'Difficulty making ends meet (1–4)',
 'financial_shock_constraint':'Unable to cover unexpected expense',
 'living_with_others':'Household size minus one',
 'children_count':'Number of children','education_years':'Years of education',
 'internet_use':'Reported internet use','household_wealth_signed_log':'Signed log of household net worth',
 'hidden_functional_need':'Good-or-better self-rating despite functional limitations',
 'symptom_health_discordance':'Poor health rating without mobility/ADL limits',
 'mobility_alone_interaction':'Mobility limitations × living alone',
 'falls_alone_interaction':'Falling × living alone',
 'cognitive_alone_interaction':'Low delayed recall × living alone',
 'multimorbidity_function_interaction':'Chronic conditions × mobility limitations',
 'vigorous_inactivity':'Rare vigorous physical activity',
 'moderate_inactivity':'Rare moderate physical activity',
 'regular_cognitive_games':'Word/number games during past year',
 'regular_reading':'Reading during past year',
 'sleep_medication':'Medication for sleep problems',
 'depression_medication':'Medication for anxiety/depression',
}
assert len(LABELS)==len(set(CORE+[x for v in FAMILIES.values() for x in v]))

def clean(s, valid_min=0,valid_max=None):
 s=pd.to_numeric(s,errors='coerce').astype(float).mask(lambda t:t<valid_min)
 if valid_max is not None:s=s.mask(s>valid_max)
 return s

def yesno(s,one=1,zero=5):
 s=pd.to_numeric(s,errors='coerce')
 return s.map({one:1.,zero:0.})

def flag(s):
 s=pd.to_numeric(s,errors='coerce')
 return s.where(s.isin([0,1])).astype(float)

def feature_matrix(raw):
 x=make_features(raw)
 def add(name,s):x[name]=s.astype(float)
 prior_count=clean(raw.hc013_,valid_max=40)
 nights=clean(raw.hc014_,valid_max=365)
 add('prior_admission_count',np.log1p(prior_count))
 add('prior_inpatient_nights',np.log1p(nights))
 rate=nights/prior_count.replace(0,np.nan)
 rate=rate.where(prior_count.notna()&nights.notna(),np.nan)
 rate=rate.where(prior_count.ne(0),0)
 add('mean_nights_per_admission',np.log1p(rate.clip(0,365)))
 add('grip_strength',clean(raw.maxgrip,valid_max=90))
 add('grip_asymmetry',clean(raw.grip_asymmetry,valid_max=90))
 # Derived memory difference may legitimately be NEGATIVE (delayed > immediate)
 add('recall_loss',pd.to_numeric(raw.memory_drop,errors='coerce').where(lambda s:s.between(-10,10)))
 for name,col in [('symptom_fatigue','symptom_fatigue'),('symptom_dizziness','symptom_dizziness'),('fear_of_falling','symptom_fear_falling')]:add(name,flag(raw[col]))
 add('pain_severity',clean(raw.ph085_,valid_max=5))
 add('recent_weight_loss',yesno(raw.ph065_))
 add('difficulty_getting_up',flag(raw.ph048d3))
 add('difficulty_walking_100m',flag(raw.ph048d1))
 meds=['ph011d1','ph011d2','ph011d3','ph011d4','ph011d6','ph011d7','ph011d8','ph011d9','ph011d10','ph011d11','ph011d13','ph011d14','ph011d15']
 med=raw[meds].apply(lambda v:flag(v));count=med.eq(1).sum(axis=1).astype(float);count[med.isna().all(axis=1)]=np.nan
 add('medication_class_count',count)
 for name,k in [('prior_stroke','ph006d4'),('prior_heart_attack','ph006d1'),('prior_diabetes','ph006d5'),('prior_lung_disease','ph006d6'),('prior_cancer','ph006d10'),('prior_dementia','ph006d16'),('prior_hip_fracture','ph006d14')]:add(name,flag(raw[k]))
 add('quality_of_life',clean(raw.casp,valid_max=48).where(lambda s:s>=12))
 add('financial_strain',clean(raw.co007_,valid_max=4).where(lambda s:s>=1))
 add('financial_shock_constraint',yesno(raw.co206_,one=5,zero=1))
 add('living_with_others',clean(raw.hhsize,valid_min=1,valid_max=20)-1)
 add('children_count',clean(raw.ch001_,valid_max=30))
 add('education_years',clean(raw.yedu,valid_max=40))
 add('internet_use',flag(raw.internet))
 wealth=pd.to_numeric(raw.hnetw,errors='coerce').astype(float).mask(lambda s:s < -9999990)
 add('household_wealth_signed_log',np.sign(wealth)*np.log1p(wealth.abs()))
 rating=x.self_rated_health;lim=x.mobility_limitations;adl=x.adl_limitations
 sufficient=rating.notna()&lim.notna()&adl.notna()
 hidden=((rating<=3)&((lim>=3)|(adl>=1))).astype(float).where(sufficient)
 poorwithout=((rating>=4)&(lim==0)&(adl==0)).astype(float).where(sufficient)
 add('hidden_functional_need',hidden)
 add('symptom_health_discordance',poorwithout)
 add('mobility_alone_interaction',lim*x.living_alone)
 add('falls_alone_interaction',x.reported_fall*x.living_alone)
 add('cognitive_alone_interaction',x.delayed_recall.le(3).astype(float).where(x.delayed_recall.notna())*x.living_alone)
 add('multimorbidity_function_interaction',x.chronic_conditions*x.mobility_limitations)
 add('vigorous_inactivity',clean(raw.br015_,valid_min=1,valid_max=4).eq(4).astype(float).where(clean(raw.br015_,valid_min=1,valid_max=4).notna()))
 add('moderate_inactivity',clean(raw.br016_,valid_min=1,valid_max=4).eq(4).astype(float).where(clean(raw.br016_,valid_min=1,valid_max=4).notna()))
 add('regular_cognitive_games',flag(raw.ac035d9))
 add('regular_reading',flag(raw.ac035d8))
 add('sleep_medication',flag(raw.ph011d9))
 add('depression_medication',flag(raw.ph011d10))
 # Cross-wave field equality + leakage audit: exact fixed column order.
 if set(x)!=set(LABELS):raise AssertionError('Unexpected engineered columns')
 return x[list(LABELS)].copy()

if __name__=='__main__':
 import sys
 a=pd.read_pickle(sys.argv[1]);b=pd.read_pickle(sys.argv[2]);x=feature_matrix(a);z=feature_matrix(b)
 print('Matrices',x.shape,z.shape);print(pd.concat([x.isna().mean(),z.isna().mean()],axis=1).to_string())
