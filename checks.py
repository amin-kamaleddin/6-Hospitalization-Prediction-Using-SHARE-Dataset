"""Run weighting and missingness checks and optional grouped cross-validation."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from analysis import CORE, FULL, SEED, feature_matrix, household_id, label
from share_hosp.evaluation import (attrition_cohort, observation_ipw, prediction,
                                   trained, weighted_metrics)
from share_hosp.feature_timing import baseline_coverscreen, no_previous_wave_household
from share_hosp.feature_search import run as search, select


def verify(cache,data,out,screen):
    out.mkdir(exist_ok=True,parents=True)
    raw=cache/'raw'
    w5,w6=[pd.read_pickle(cache/'processed'/f'w{w}_shared.pkl') for w in (5,6)]
    x5=feature_matrix(w5)
    y=label(w5,'any'); g=household_id(w5).to_numpy()
    tr,t=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x5,y,g))
    x=x5.iloc[tr].reset_index(drop=True)
    z=no_previous_wave_household(w6,baseline_coverscreen(raw,5))
    reduced=[k for k in FULL if k in CORE or x[k].isna().mean()<.30]
    assert set(CORE) <= set(reduced) <= set(FULL)
    assert all(x[k].isna().mean() >= .30 for k in set(FULL)-set(reduced))
    fitted={k:trained(x[cols],y[tr],g[tr],'CatBoost') for k,cols in [('Expanded',FULL),('Reduced',reduced)]}
    rows=[]
    for w,full,test in [(5,w5,w5.iloc[t]),(6,w6,w6.loc[z])]:
        survey=data/f'sharew{w+1}_rel9-0-0_ALL_datasets_stata.zip'
        base=attrition_cohort(w,cache/'processed',raw,survey,w+1)
        base['observed']=base.mergeid.isin(full.mergeid).astype(int)
        wt,_=observation_ipw(base,test,household_id(test))
        X=feature_matrix(test)
        p=prediction(*fitted['Expanded'],X[FULL])
        reduced_risk=prediction(*fitted['Reduced'],X[reduced])
        yy=label(test,'any')
        rows.append(dict(wave=w,n=len(test),baseline=len(base),deceased=base.recorded_deceased_next.sum(),
            unmatched_prior_rate=base.loc[~base.follow_hc_module_matched,'prior_hosp'].mean(),
            included=base.loc[base.observed.eq(1),'prior_hosp'].mean(),
            reduced_auc=roc_auc_score(yy,reduced_risk),**weighted_metrics(yy,p,wt)))
    outdata=pd.DataFrame(rows)
    print(outdata.to_string(index=False))
    outdata.to_csv(out/'sensitivity.csv',index=False)
    if screen:
        _,b=search(x,y[tr],g[tr],out)
        print(select(b))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['cache','data','out']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--screen',action='store_true',help='Repeat original, longer model search')
    verify(**vars(ap.parse_args()))
