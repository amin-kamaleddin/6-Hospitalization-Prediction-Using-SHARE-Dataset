"""Prespecified clinical feature map, proper scores, decision analysis and aggregate reporting.

No person-level tables or predictions are written by this module.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, precision_score, recall_score)

SEED=20261007
# Harmonised, clinically feasible, baseline-only predictors. Fixed without access to follow-up labels.
FEATURES = [
    ('age','Age (years)','continuous','age'),
    ('female','Female sex','binary','gender'),
    ('prior_hospitalization','Hospitalized in prior 12 months','binary','hospitalized'),
    ('chronic_conditions','Number of chronic conditions','count','chronic'),
    ('self_rated_health','Self-rated health (1=excellent; 5=poor)','ordinal','sphus'),
    ('adl_limitations','ADL limitations','count','adl'),
    ('iadl_limitations','IADL limitations','count','iadl'),
    ('mobility_limitations','Mobility limitations','count','mobility'),
    ('physical_inactivity','Physically inactive','binary','phinact'),
    ('bmi','Body-mass index (kg/m²)','continuous','bmi'),
    ('depressive_symptoms','EURO-D depression symptoms','count','eurod'),
    ('living_alone','Lives alone','binary','living_alone'),
    ('reported_fall','Reported falling','binary','symptom_falling'),
    ('delayed_recall','Delayed word recall score','count','cf016tot'),
    ('loneliness_score','Loneliness score','ordinal','loneliness'),
]
LABELS={t[0]:t[1] for t in FEATURES}
TYPES={t[0]:t[2] for t in FEATURES}
BASIC=['age','female','prior_hospitalization']
CLINICAL=['age','female','prior_hospitalization','chronic_conditions','self_rated_health','adl_limitations','iadl_limitations','mobility_limitations']


def clean_numeric(raw: pd.Series) -> pd.Series:
    s=pd.to_numeric(raw,errors='coerce').astype('float64')
    return s.mask(s < 0)


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    required={t[3] for t in FEATURES}
    missing=required-set(data.columns)
    if missing: raise ValueError(f'Missing harmonised baseline fields: {sorted(missing)}')
    x=pd.DataFrame(index=data.index)
    for name,_,_,original in FEATURES:
        x[name]=clean_numeric(data[original])
    sex=clean_numeric(data['gender'])
    x['female'] = sex.eq(2).where(sex.isin([1,2]), np.nan).astype(float)
    # Raw prior hospitalization is already verified as 1/0 in cohorts.py.
    for name in ['prior_hospitalization','physical_inactivity','living_alone','reported_fall']:
        x[name]=x[name].where(x[name].isin([0,1]))
    x['self_rated_health']=x['self_rated_health'].where(x['self_rated_health'].between(1,5))
    x['bmi']=x['bmi'].where(x['bmi'].between(10,80))
    x['age']=x['age'].where(x['age'].between(50,115))
    x['delayed_recall']=x['delayed_recall'].where(x['delayed_recall'].between(0,10))
    x['loneliness_score']=x['loneliness_score'].where(x['loneliness_score'].between(3,9))
    if list(x.columns) != [f[0] for f in FEATURES]: raise AssertionError('Predictor mismatch')
    return x


def distribution_table(x:pd.DataFrame,y:np.ndarray,cohort:str) -> pd.DataFrame:
    y=np.asarray(y).astype(int)
    rows=[]
    for c,label,kind,source in FEATURES:
        vals=x[c]
        neg=vals[y==0].dropna();pos=vals[y==1].dropna()
        def describe(z):
            if len(z)==0:return 'NA'
            if kind=='binary': return f'{int(z.sum()):,}/{len(z):,} ({100*z.mean():.1f}%)'
            if kind in ('ordinal','count'):
                return f'{z.median():.1f} [{z.quantile(.25):.1f}, {z.quantile(.75):.1f}]'
            return f'{z.mean():.1f} ({z.std():.1f})'
        # SMD (means for count/ordinal): descriptive imbalance only; NO inferential p-values.
        a=float(neg.mean());b=float(pos.mean())
        sd=np.sqrt((float(neg.var())+float(pos.var()))/2)
        smd=(b-a)/sd if sd>0 else np.nan
        rows.append(dict(cohort=cohort,predictor=c,label=label,variable_type=kind,
           no_hospitalization=describe(neg),hospitalized=describe(pos),
           no_hosp_n=int((y==0).sum()),hosp_n=int((y==1).sum()),
           no_hosp_missing=int(vals[y==0].isna().sum()),hosp_missing=int(vals[y==1].isna().sum()),
           smd=float(smd)))
    return pd.DataFrame(rows)


def missing_shift(x5,x6):
    rows=[]
    for c in x5:
        a=x5[c]; b=x6[c]
        def mean_std(z):
            return float(z.mean()),float(z.std())
        ma,sa=mean_std(a);mb,sb=mean_std(b)
        pooled=np.sqrt((sa**2+sb**2)/2)
        rows.append(dict(predictor=c,label=LABELS[c],wave5_n=len(a),wave6_n=len(b),
             wave5_missing_pct=100*float(a.isna().mean()),wave6_missing_pct=100*float(b.isna().mean()),
             wave5_mean=ma,wave6_mean=mb,
             wave6_minus_wave5_smd=(mb-ma)/pooled if pooled else np.nan))
    return pd.DataFrame(rows)


def basic_metrics(y,p,constant_p):
    y=np.asarray(y).astype(int);p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    if len(y)==0 or len(set(y))!=2: raise ValueError('Need both outcome classes')
    log_odds=logit(p).reshape(-1,1)
    fit=LogisticRegression(C=1e6,max_iter=200,tol=1e-7).fit(log_odds,y)
    # Calibration in the large: offset logit(p) with slope 1, solving intercept via 1D root.
    from scipy.optimize import brentq
    intercept=float(brentq(lambda a: (expit(log_odds[:,0]+a)-y).mean(),-15,15))
    top=int(np.ceil(len(y)*.2));rank=np.argsort(-p,kind='stable')[:top]
    return dict(n=int(len(y)),events=int(y.sum()),event_rate=float(y.mean()),
        auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),
        brier=float(brier_score_loss(y,p)),constant_brier=float(brier_score_loss(y,np.full(len(y),constant_p))),
        brier_skill=float(1-brier_score_loss(y,p)/brier_score_loss(y,np.full(len(y),constant_p))),
        log_loss=float(log_loss(y,p)),calibration_intercept=intercept,
        calibration_slope=float(fit.coef_[0,0]),
        mean_predicted_risk=float(p.mean()),observed_risk=float(y.mean()),
        top20_capture=float(y[rank].sum()/y.sum()),top20_precision=float(y[rank].mean()))


def net_benefit(y,probs,t):
    y=np.asarray(y).astype(bool); probs=np.asarray(probs)
    chosen=probs>=t
    return (np.sum(chosen & y)-np.sum(chosen & ~y)*t/(1-t))/len(y)


def decision_table(y,chosen,baseline,setting,thresholds=(.10,.15,.20,.25,.30)):
    y=np.asarray(y).astype(int);chosen=np.asarray(chosen);base=np.asarray(baseline)
    rows=[]
    for t in thresholds:
        def record(p):
            treat=p>=t
            n_treat=int(treat.sum());tp=int((treat & (y==1)).sum());fp=int((treat & (y==0)).sum())
            return dict(selected=n_treat,selected_pct=100*n_treat/len(y),true_positive=tp,
                        false_positive=fp,ppv=(tp/n_treat if n_treat else np.nan),
                        sensitivity=tp/y.sum(),specificity=1-fp/(len(y)-y.sum()),
                        net_benefit=net_benefit(y,p,t))
        for key,p in [('Final clinical model',chosen),('Age-sex-prior-use comparator',base),
                      ('Treat all',np.ones(len(y))),('Treat none',np.zeros(len(y)))]:
            rows.append(dict(cohort=setting,threshold=t,strategy=key,**record(p)))
    return pd.DataFrame(rows)


def bootstrap_metrics(y,p,groups,constant_p,repeats=200,seed=SEED):
    """Stratified? No: cluster bootstrap resampling of households, honest event-rate variation."""
    y=np.asarray(y).astype(int);p=np.asarray(p)
    _,i=np.unique(np.asarray(groups).astype(str),return_inverse=True)
    n=i.max()+1
    rng=np.random.default_rng(seed)
    arr={'auc':[],'ap':[],'brier':[],'event_rate':[]}
    for _ in range(repeats):
        weights=np.bincount(rng.integers(0,n,size=n),minlength=n)[i]
        valid=weights>0
        if y[valid].min()==y[valid].max():continue
        arr['auc'].append(float(roc_auc_score(y,p,sample_weight=weights)))
        arr['ap'].append(float(average_precision_score(y,p,sample_weight=weights)))
        arr['brier'].append(float(np.average((y-p)**2,weights=weights)))
        arr['event_rate'].append(float(np.average(y,weights=weights)))
    if len(arr['auc'])<int(.9*repeats):raise ValueError('Insufficient bootstrap draws')
    return {f'{name}_{suffix}':float(np.quantile(values,q))
       for name,values in arr.items() for suffix,q in [('ci_low',.025),('ci_high',.975)]}


def calibration_data(y,p,setting,model_name='Final clinical model',bins=10):
    tmp=pd.DataFrame({'p':p,'y':y})
    tmp['decile']=pd.qcut(tmp['p'].rank(method='first'),bins,labels=False)+1
    tab=tmp.groupby('decile').agg(n=('y','size'),observed=('y','mean'),predicted=('p','mean'),
                                   events=('y','sum')).reset_index()
    tab.insert(0,'model',model_name);tab.insert(0,'cohort',setting)
    return tab


def subgroup_table(df,x,y,p,cohort,comparison_p=None):
    ages=pd.cut(x.age,[49,64,74,84,120],labels=['50–64','65–74','75–84','85+'])
    groups={'Age band':ages,'Sex':x.female.map({0:'Male',1:'Female'}),
            'Prior hospitalization':x.prior_hospitalization.map({0:'No',1:'Yes'}),
            'Self-rated health':pd.cut(x.self_rated_health,[0,2,3,5],labels=['Excellent/very good','Good','Fair/poor'])}
    group_country=df.country.apply(lambda v: f'{int(v)}' if pd.notna(v) else 'NA')
    groups['SHARE country code']=group_country
    rows=[]
    for groupname,g in groups.items():
        for k in sorted(g.dropna().unique(),key=lambda z:str(z)):
            mask=g.eq(k).fillna(False).to_numpy();z=np.asarray(y)[mask];q=np.asarray(p)[mask]
            if len(z)<150 or z.sum()<10 or len(z)-z.sum()<10:continue
            rows.append(dict(cohort=cohort,group=groupname,level=str(k),n=int(len(z)),events=int(z.sum()),
                             event_rate=float(z.mean()),mean_risk=float(q.mean()),auc=float(roc_auc_score(z,q)),
                             brier=float(np.mean((z-q)**2)),
                             ap=float(average_precision_score(z,q))))
    return pd.DataFrame(rows)


def paired_bootstrap_comparisons(y,p_model,p_basic,groups,cohort,repeats=200,seed=SEED):
    """Household-paired percentile CIs for incremental discrimination, Brier and net benefit.

    All predictions are frozen; these bootstrap draws resample only EVALUATION
    households, never trigger refitting, threshold choice or model selection.
    Positive Brier improvement = lower error for clinical model.
    """
    y=np.asarray(y,dtype=int);pm=np.asarray(p_model,dtype=float);pb=np.asarray(p_basic,dtype=float)
    _,i=np.unique(np.asarray(groups).astype(str),return_inverse=True)
    ng=i.max()+1
    rng=np.random.default_rng(seed)
    thresholds=[.10,.15,.20,.25,.30]
    def weighted_net(probs,t,w):
        treat=probs>=t
        return float(np.sum(w*((treat&(y==1))-(t/(1-t))*(treat&(y==0))))/np.sum(w))
    def scores(w):
        out={'delta_auc':float(roc_auc_score(y,pm,sample_weight=w)-roc_auc_score(y,pb,sample_weight=w)),
             'brier_improvement':float(np.average((y-pb)**2-(y-pm)**2,weights=w))}
        for t in thresholds:
            out[f'delta_net_benefit_{t:.2f}']=weighted_net(pm,t,w)-weighted_net(pb,t,w)
        return out
    point=scores(np.ones(len(y)))
    draws={k:[] for k in point}
    for _ in range(repeats):
        w=np.bincount(rng.integers(0,ng,size=ng),minlength=ng)[i]
        if len(np.unique(y[w>0]))<2:continue
        values=scores(w)
        for k,v in values.items():draws[k].append(v)
    if len(draws['delta_auc'])<repeats*.9:raise ValueError('Insufficient paired bootstrap draws')
    return pd.DataFrame([dict(cohort=cohort,contrast=k,estimated_difference=v,
                 ci_low=float(np.quantile(draws[k],.025)),
                 ci_high=float(np.quantile(draws[k],.975)),n_records=len(y),
                 n_households=int(ng),bootstrap_repeats=len(draws[k])) for k,v in point.items()])
