"""Household-based evaluation, calibration, follow-up and predictor analyses.

Models are fitted and calibrated in the development sample. The later wave
provides a separate test. Subgroup and predictor omission analyses are
exploratory. All input files, intermediate files and outputs are local.
"""
from __future__ import annotations
import argparse, io, json, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline as sk_make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from .modeling import (SEED, label, household_id, group_crossfit_calibration,
                       make_pipeline, apply_calibration)
from .feature_sets import feature_matrix, CORE, FAMILIES, SECOND_STAGE
from .feature_timing import (baseline_coverscreen, future_coverscreen,
                             interval_months, no_previous_wave_household)
from .clinical_stats import paired_bootstrap_comparisons

def note(msg):print('[EVALUATION]',msg,flush=True)

def reading_zip(zip_path, wave, module, cols, categorical=False):
    member=f'sharew{wave}_rel9-0-0_{module}.dta'
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as f:
            return pd.read_stata(io.BytesIO(f.read()),columns=cols,convert_categoricals=categorical)

def auc_boot(y,p,hh,reps=350,seed=SEED):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float);g=np.asarray(hh).astype(str)
    _,idx=np.unique(g,return_inverse=True);ng=idx.max()+1
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(reps):
        w=np.bincount(rng.integers(ng,size=ng),minlength=ng)[idx]
        if len(np.unique(y[w>0]))<2:continue
        draws.append(roc_auc_score(y,p,sample_weight=w))
    return (float(np.quantile(draws,.025)),float(np.quantile(draws,.975))) if len(draws)>reps*.9 else (np.nan,np.nan)

def metrics(y,p,hh=None,bootstrap=0,seed=SEED):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if len(y)<20 or min(y.sum(),len(y)-y.sum())<8:return {}
    prevalence=float(y.mean());bs=float(np.mean((p-y)**2))
    logp=logit(np.clip(p,1e-7,1-1e-7))
    d={'n':len(y),'events':int(y.sum()),'event_rate':prevalence,
       'mean_predicted_risk':float(p.mean()),'auc':float(roc_auc_score(y,p)),
       'ap':float(average_precision_score(y,p)),
       'brier':bs,'brier_reference_cohort':prevalence*(1-prevalence),
       'scaled_brier_skill':float(1-bs/(prevalence*(1-prevalence))),
       'prediction_minus_observed':float(p.mean()-prevalence)}
    try:
        intercept_fit=sm.GLM(y,np.ones((len(y),1)),family=sm.families.Binomial(),offset=logp)
        slope_fit=sm.GLM(y,sm.add_constant(logp),family=sm.families.Binomial())
        if hh is not None:
            # Cluster robust confidence intervals; no bootstrap-fitting of models.
            intmod=intercept_fit.fit(cov_type='cluster',cov_kwds={'groups':np.asarray(hh)},disp=0)
            slmod=slope_fit.fit(cov_type='cluster',cov_kwds={'groups':np.asarray(hh)},disp=0)
        else:
            intmod=intercept_fit.fit(disp=0);slmod=slope_fit.fit(disp=0)
        d.update(calibration_intercept=float(intmod.params[0]),
                 calibration_intercept_lo=float(intmod.conf_int()[0,0]),
                 calibration_intercept_hi=float(intmod.conf_int()[0,1]),
                 calibration_slope=float(slmod.params[1]),
                 calibration_slope_lo=float(slmod.conf_int()[1,0]),
                 calibration_slope_hi=float(slmod.conf_int()[1,1]))
    except Exception as e:
        note('Calibration model issue: '+repr(e))
        d.update({k:np.nan for k in ['calibration_intercept','calibration_intercept_lo','calibration_intercept_hi','calibration_slope','calibration_slope_lo','calibration_slope_hi']})
    if bootstrap:
        d['auc_lo'],d['auc_hi']=auc_boot(y,p,hh,reps=bootstrap,seed=seed)
    return d

def safe_ct(country, code_map):
    if pd.isna(country):return 'Unrecorded country'
    return code_map.get(int(country),f'Country {int(country)}')

def soft_group(x,nmin=80):return np.asarray(x,dtype=bool)

def trained(X,y,groups,name):
    calibration,oof=group_crossfit_calibration(X,y,groups,name,k=3)
    pipe=make_pipeline(name,X)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');pipe.fit(X,y)
    return pipe,calibration

def prediction(model,cal,X):return apply_calibration(cal,model.predict_proba(X)[:,1])

def attrition_cohort(baseline_wave,processed,raw,zip_follow,follow_wave,whole_w5=None):
    """All aged>=50 baseline respondents in first imputation implicate.

    Distinguish no linked follow-up health module from invalid outcome response;
    identify deaths only when recorded in the follow-up coverscreen.
    """
    source=raw/f'sharew{baseline_wave}_rel9-0-0_gv_imputations.dta'
    a=pd.read_stata(source,columns=['mergeid','age','gender','chronic','implicat'],convert_categoricals=False)
    a=a.loc[(a.implicat==1)&(a.age>=50),['mergeid','age','gender','chronic']].copy()
    a['female']=(a.gender==2).astype(float)
    a['chronic']=pd.to_numeric(a.chronic,errors='coerce').mask(lambda v:v<0)
    b=pd.read_stata(raw/f'sharew{baseline_wave}_rel9-0-0_hc.dta',columns=['mergeid','hc012_'],convert_categoricals=False).drop_duplicates('mergeid')
    cv=pd.read_stata(raw/f'sharew{baseline_wave}_rel9-0-0_cv_r.dta',columns=['mergeid','country'],convert_categoricals=False).drop_duplicates('mergeid')
    a=a.merge(b,on='mergeid',how='left',validate='one_to_one').merge(cv,on='mergeid',how='left',validate='one_to_one')
    a['prior_hosp']=a.hc012_.map({1.:1.,5.:0.})
    if follow_wave==7:
        # Read the Wave 7 coverscreen directly from the local archive.
        cv7=reading_zip(zip_follow,7,'cv_r',['mergeid','deceased','interview'],False)
    else:
        cv7=pd.read_stata(raw/f'sharew{follow_wave}_rel9-0-0_cv_r.dta',columns=['mergeid','deceased','interview'],convert_categoricals=False)
    cv7=cv7.drop_duplicates('mergeid')
    foll=reading_zip(zip_follow,follow_wave,'hc',['mergeid','hc012_'],False).drop_duplicates('mergeid') if follow_wave==7 else pd.read_stata(raw/f'sharew{follow_wave}_rel9-0-0_hc.dta',columns=['mergeid','hc012_'],convert_categoricals=False).drop_duplicates('mergeid')
    a=a.merge(cv7,on='mergeid',how='left',validate='one_to_one',suffixes=('','_follow'))
    foll['_had_future_hc']=1
    a=a.merge(foll.rename(columns={'hc012_':'follow_hc012_'}),on='mergeid',how='left',validate='one_to_one')
    a['follow_hc_module_matched']=a._had_future_hc.eq(1)
    a['valid_hospital_response']=a.follow_hc012_.isin([1,5]).astype(int)
    a['observed']=a['valid_hospital_response'].copy() # replaced with final analytic inclusion below
    # Death is observed only when recorded in the coverscreen. Missing status does not imply survival.
    a['recorded_deceased_next']=a.deceased.eq(1).fillna(False)
    a['outcome_missing_module']=a.follow_hc012_.isna()
    a['outcome_invalid_answer']=a.follow_hc012_.notna() & ~a.follow_hc012_.isin([1,5])
    assert a.mergeid.is_unique and not a.empty
    return a

def observation_ipw(baseline,eligible_subset,hh_of_subset):
    """Exploratory observation-weighted evaluation under conditional MAR.

    No mortality competing-risk adjustment. Values clipped, predictors available for
    both respondents and nonrespondents at baseline. Country included only in
    OBSERVATION model, not in hospitalization prediction model.
    """
    cols=['age','female','prior_hosp','chronic','country']
    inp=baseline[cols].copy()
    inp['country']=inp.country.fillna(-999).astype(str)
    pre=ColumnTransformer([('num',sk_make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),['age','female','prior_hosp','chronic']),
                           ('country',OneHotEncoder(handle_unknown='ignore'),['country'])])
    obs=sk_make_pipeline(pre,LogisticRegression(C=1,max_iter=650,solver='lbfgs'))
    obs.fit(inp,baseline.observed)
    mu=np.clip(obs.predict_proba(inp)[:,1],0.05,.95)
    full=baseline[['mergeid']].copy();full['obs_prob']=mu
    joined=eligible_subset[['mergeid']].merge(full,on='mergeid',how='left',validate='one_to_one')
    p=np.asarray(joined.obs_prob)
    if not np.isfinite(p).all():raise AssertionError('Bad observation weights')
    return 1/p,dict(min_observation_probability=float(mu.min()),mean_observation_probability=float(mu.mean()),
                    untrimmed_max_inverse_weight=float(1/mu.min()),mean_evaluation_weight=float(np.mean(1/p)),max_evaluation_weight=float(np.max(1/p)))

def weighted_metrics(y,p,wt):
    y=np.asarray(y);p=np.asarray(p);wt=np.asarray(wt)
    prev=np.average(y,weights=wt)
    br=np.average((y-p)**2,weights=wt)
    return dict(weighted_observed_rate=float(prev),weighted_predicted_rate=float(np.average(p,weights=wt)),
                weighted_auc=float(roc_auc_score(y,p,sample_weight=wt)),weighted_brier=float(br),
                weighted_scaled_brier_skill=float(1-br/(prev*(1-prev))))

def missingness(x5,x6,c5,c6,new,shared,code_map):
    names=['financial_strain','financial_shock_constraint','children_count','quality_of_life',
           'household_wealth_signed_log','internet_use','education_years','living_with_others']
    rows=[]
    for era,xx,cc,mask in [('Wave 5 development',x5,c5,np.ones(len(x5),bool)),
                           ('Wave 6 independent shared countries',x6,c6,new&shared),
                           ('Wave 6 independent new countries',x6,c6,new&~shared)]:
        for c in names:
            z=xx.loc[mask,c];rows.append(dict(cohort=era,feature=c,n=len(z),n_missing=int(z.isna().sum()),percent_missing=100*z.isna().mean(),level='Aggregate'))
        d=pd.DataFrame({'country':cc[mask]})
        for code in sorted(pd.unique(d.country.dropna())):
            country_mask=mask&(cc==code)
            if int(country_mask.sum())<20:continue
            for c in ['financial_strain','financial_shock_constraint','children_count']:
                z=xx.loc[country_mask,c]
                rows.append(dict(cohort=era,feature=c,n=len(z),n_missing=int(z.isna().sum()),percent_missing=100*z.isna().mean(),level=safe_ct(code,code_map)))
    return pd.DataFrame(rows)

def _private_path(value: Path) -> Path:
    """Keep user inputs and generated files outside version control."""
    path = Path(value).expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]
    if path.is_relative_to(repository) or any(
        (folder / ".git").exists() for folder in (path, *path.parents)
    ):
        raise ValueError("Use a private location outside any Git repository.")
    return path


def run(out: Path, private: Path, zip6: Path, zip7: Path, bootstrap=300, reference=None):
    """Run optional diagnostics and optionally compare to a local historical CSV."""
    out, private, zip6, zip7 = map(_private_path, (out, private, zip6, zip7))
    if bootstrap < 1:
        raise ValueError("Use a positive number of bootstrap replicates.")
    if reference is not None:
        reference = _private_path(reference)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    tabs = _private_path(out / "tables")
    tabs.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw=private/'raw';proc=private/'processed'
    w5=pd.read_pickle(proc/'w5_shared.pkl');w6=pd.read_pickle(proc/'w6_shared.pkl')
    y5=label(w5,'any');y6=label(w6,'any');g5=household_id(w5).to_numpy();g6=household_id(w6).to_numpy()
    x5=feature_matrix(w5);x6=feature_matrix(w6)
    selected=SECOND_STAGE['11_Core_phenotype_social_utilization']
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    tr,hold=next(splitter.split(x5,y5,g5))
    xd=x5.iloc[tr].reset_index(drop=True);yd=y5[tr];gd=g5[tr]
    xt=x5.iloc[hold].reset_index(drop=True);yt=y5[hold];gt=g5[hold]
    note(f'Train exact original split: {len(tr)}, hold {len(hold)}')
    models={};pred={}
    for model,cols,algorithm in [('Expanded (34)',selected,'CatBoost'),('Clinical (15)',CORE,'CatBoost'),('Basic (3)',['age','female','prior_hospitalization'],'Logistic Regression')]:
        note('TRAIN '+model)
        mdl,cal=trained(xd[cols],yd,gd,algorithm)
        models[model]=(mdl,cal,cols)
        pred[model]={'internal':prediction(mdl,cal,xt[cols]),'temporal':prediction(mdl,cal,x6[cols])}
    note('Original model fit completed')
    cv5=baseline_coverscreen(raw,5);cv6=baseline_coverscreen(raw,6);cv7=future_coverscreen(zip7,7)
    gap5=interval_months(w5,cv5,cv6);gap6=interval_months(w6,cv6,cv7)
    new=no_previous_wave_household(w6,cv5)
    common=np.isin(w6.country.to_numpy(),np.unique(w5.country.dropna()))
    country=w6.country.to_numpy();countrymap={int(k):str(v) for k,v in pd.read_stata(raw/'sharew6_rel9-0-0_cv_r.dta',iterator=True).value_labels().get('country',{}).items()}
    assert countrymap and new.any() and not set(g6[new]).intersection(g5)
    status=np.where(common,'Previously represented country','Country not represented in W5 development')
    # Aggregate analyses: geography and subgroup differences.
    rows=[];contrast=[];smooth=[]
    groups={'Internal W5→6 test':('internal',np.ones(len(yt),dtype=bool),yt,gt),
            'Temporal W6→7 independent':('temporal',new,y6,g6),
            'Temporal independent, shared countries':('temporal',new&common,y6,g6),
            'Temporal independent, additional countries':('temporal',new&~common,y6,g6),
            'Temporal W6→7 all':('temporal',np.ones(len(y6),dtype=bool),y6,g6)}
    for key,(co,mask,y,g) in groups.items():
        yy=y[mask];hh=g[mask]
        for j,(name,pool) in enumerate(pred.items()):
            pp=pool[co][mask]; vals=metrics(yy,pp,hh,bootstrap=bootstrap,seed=SEED+j+len(key))
            rows.append(dict(cohort=key,model=name,**vals))
            if name=='Expanded (34)' and len(yy)>250:
                smth=lowess(yy,pp,frac=.4,it=0,return_sorted=True)
                unique_idx=np.unique(np.round(smth[:,0],4),return_index=True)[1]
                curve=smth[unique_idx]
                ids=np.linspace(0,len(curve)-1,min(150,len(curve))).astype(int)
                smooth.extend([dict(cohort=key,predicted_probability=float(px),smoothed_observed=float(py)) for px,py in curve[ids]])
        if key!='Temporal W6→7 all':
            for comp in ['Clinical (15)','Basic (3)']:
                r=paired_bootstrap_comparisons(yy,pred['Expanded (34)'][co][mask],pred[comp][co][mask],hh,key,seed=SEED+132,repeats=bootstrap)
                r['comparator']=comp;contrast.append(r)
        note(f'GEOGRAPHY: {key} | n {len(yy)} auc {rows[-3]["auc"]:.4f} scaled Brier {rows[-3]["scaled_brier_skill"]:.3f}')
    perf=pd.DataFrame(rows);perf.to_csv(tabs/'T01_geographic_model_performance.csv',index=False)
    contrast=pd.concat(contrast,ignore_index=True);contrast.to_csv(tabs/'T02_geographic_paired_differences.csv',index=False)
    pd.DataFrame(smooth).to_csv(tabs/'T03_smoothed_calibration.csv',index=False)
    # Country-specific descriptive performance, with missing identifiers counted separately.
    cy=[]
    for code,dd in pd.Series(country[new]).value_counts(dropna=False).items():
        zz=new & (pd.isna(country) if pd.isna(code) else (country==code))
        if zz.sum()<20:continue
        yy=y6[zz];pp=pred['Expanded (34)']['temporal'][zz];hh=g6[zz]
        d=metrics(yy,pp,hh,bootstrap=120 if zz.sum()>250 and yy.sum()>25 else 0)
        cy.append(dict(country_code=code,country=safe_ct(code,countrymap),
                       geography=('Shared' if pd.notna(code) and code in np.unique(w5.country) else 'Additional'),**d))
    ctab=pd.DataFrame(cy).sort_values(['geography','country']);ctab.to_csv(tabs/'T04_country_specific_performance.csv',index=False)
    # Quantify missing-country observations (can be suppressed in by-country table)
    audit=pd.DataFrame([dict(n_independent=int(new.sum()),n_shared=int((new&common).sum()),n_additional=int((new&~common).sum()),
       n_country_missing=int((new&pd.isna(country)).sum()),n_identified_in_country_table=int(ctab.n.sum()),
       countries_in_first=int(w5.country.nunique()),additional_country_codes=','.join(str(int(k)) for k in sorted(set(country[new&~common][~pd.isna(country[new&~common])]))))])
    audit.to_csv(tabs/'T05_country_reconciliation.csv',index=False)
    # Four clinically relevant subgroups, explicitly missing group membership.
    category={'Age':pd.cut(x6.age,[49,64,74,84,125],labels=['50–64','65–74','75–84','85+']).astype('object'),
              'Sex':x6.female.map({0:'Male',1:'Female'}),
              'Prior hospitalization':x6.prior_hospitalization.map({0:'No',1:'Yes'}),
              'Geographical history':pd.Series(status,index=x6.index)}
    sub=[]
    for title,series in category.items():
        for item in list(series.dropna().unique())+(['Missing'] if int(series.isna().sum())>0 else []):
            zz=new & (series.isna().to_numpy() if item=='Missing' else series.eq(item).fillna(False).to_numpy())
            if zz.sum()<80 or y6[zz].sum()<10:continue
            yy=y6[zz];hh=g6[zz]
            for model in ['Expanded (34)','Clinical (15)']:
                pp=pred[model]['temporal'][zz]
                d=metrics(yy,pp,hh,bootstrap=200 if zz.sum()>300 and yy.sum()>40 else 0)
                sub.append(dict(group=title,level=item,model=model,missing_group_n=int(series.isna().sum()),**d))
    pd.DataFrame(sub).to_csv(tabs/'T06_subgroup_calibration.csv',index=False)
    # Ascertainment-window sensitivity (not full 2-year incidence).
    windows={'12–17 months':(gap6>=12)&(gap6<18), '18–23 months':(gap6>=18)&(gap6<24),
             '24–30 months':(gap6>=24)&(gap6<=30), '31+ months':(gap6>30)}
    gaptable=[]
    for win,mask in windows.items():
        zz=new&mask
        if zz.sum()<80:continue
        for model in ['Expanded (34)','Clinical (15)']:
            d=metrics(y6[zz],pred[model]['temporal'][zz],g6[zz],bootstrap=150 if zz.sum()>=300 else 0)
            gaptable.append(dict(interval=win,model=model,months_ascertainment_not_covered_from_baseline='gap - 12 (not observed)',**d))
    pd.DataFrame(gaptable).to_csv(tabs/'T07_interview_gap_strata.csv',index=False)
    # Predictors whose missingness is plausibly structural / country-specific.
    missingness(xd,x6,w5.country.iloc[tr].reset_index(drop=True).to_numpy(),country,new,common,countrymap).to_csv(tabs/'T08_socioeconomic_missingness_by_country.csv',index=False)
    # Baseline attrition/recorded deaths. Full eligible population, not only analytic cases.
    attr=[];weighttable=[]
    for period,base_wave,follow_wave,pop,zipf,eligible in [('W5→6',5,6,w5,zip6,None),('W6→7',6,7,w6,zip7,new)]:
        z=attrition_cohort(base_wave,proc,raw,zipf,follow_wave)
        fromco=set(pop.mergeid)
        assert fromco.issubset(set(z.loc[z.valid_hospital_response==1,'mergeid'])), f'{period} outcome mismatch!'
        z['included']=z.mergeid.isin(fromco)
        z['observed']=z.included.astype(int) # analytic inclusion includes module-linked predictor eligibility
        statuses={'Included with valid hospitalization response':z.included,
                  'Excluded: no matching follow-up healthcare module':~z.included & ~z.follow_hc_module_matched,
                  'Excluded: follow-up hospitalization response missing/invalid':~z.included & z.follow_hc_module_matched & z.valid_hospital_response.eq(0),
                  'Excluded: other analytic or baseline-module restriction':~z.included & z.valid_hospital_response.eq(1)}
        for kind,m in statuses.items():
            d=z.loc[m]
            attr.append(dict(pair=period,group=kind,n=len(d),n_recorded_dead=int(d.recorded_deceased_next.sum()),
                 mean_baseline_age=float(d.age.mean()),pct_female=float(100*d.female.mean()),
                 prior_hospitalization_n=int(d.prior_hosp.notna().sum()),pct_prior_hospitalization=float(100*d.prior_hosp.mean()),
                 mean_chronic_conditions=float(d.chronic.mean())))
        attr.append(dict(pair=period,group='All baseline age ≥50',n=len(z),n_recorded_dead=int(z.recorded_deceased_next.sum()),
                   mean_baseline_age=float(z.age.mean()),pct_female=float(100*z.female.mean()),
                   prior_hospitalization_n=int(z.prior_hosp.notna().sum()),pct_prior_hospitalization=float(100*z.prior_hosp.mean()),
                   mean_chronic_conditions=float(z.chronic.mean())))
        observed_records=(w5.iloc[hold] if period=='W5→6' else w6.loc[new])
        yy=yt if period=='W5→6' else y6[new]
        pp=pred['Expanded (34)']['internal'] if period=='W5→6' else pred['Expanded (34)']['temporal'][new]
        wt,info=observation_ipw(z,observed_records,gt if period=='W5→6' else g6[new]);wm=weighted_metrics(yy,pp,wt)
        before=metrics(yy,pp)
        weighttable.append(dict(cohort=period,unweighted_auc=before['auc'],unweighted_event_rate=before['event_rate'],
               unweighted_predicted_risk=before['mean_predicted_risk'],unweighted_brier=before['brier'],
               **wm,**info,assumption='Missing at random conditional on baseline covariates; not mortality correction'))
        note(f'ATTRITION {period} baseline {len(z)} recorded-dead {z.recorded_deceased_next.sum()} observed {z.observed.sum()}')
    pd.DataFrame(attr).to_csv(tabs/'T09_followup_selection_and_recorded_death.csv',index=False)
    pd.DataFrame(weighttable).to_csv(tabs/'T10_exploratory_observation_weighted_performance.csv',index=False)
    # Exploratory domain omissions do not alter model selection.
    domain={'Core + prior-use intensity':CORE+FAMILIES['Utilization depth'],
            'Core + diseases and medication':CORE+FAMILIES['Multimorbidity phenotype'],
            'Core + added socioeconomic':CORE+FAMILIES['Social and financial vulnerability'],
            'Core + detailed use + diseases':CORE+FAMILIES['Utilization depth']+FAMILIES['Multimorbidity phenotype']}
    # Deletion sensitivity for ≥30% development-missingness variables.
    missing_dev=xd[selected].isna().mean()
    removed=[c for c in selected if float(missing_dev[c])>=.30 and c not in CORE]
    domain['Expanded minus ≥30%-missing additional features']=[c for c in selected if c not in removed]
    note('DROP HIGH MISSING extra features: '+str(removed))
    domainrows=[]
    for name,cols in domain.items():
        note('EXPLORATORY ABLATION '+name+' n='+str(len(cols)))
        mod,cal=trained(xd[cols],yd,gd,'CatBoost')
        for dataset,xx,yy,gh,mask,ref in [('W5→6 internal',xt,yt,gt,np.ones(len(xt),bool),pred['Clinical (15)']['internal']),
                                         ('W6→7 independent',x6,y6,g6,new,pred['Clinical (15)']['temporal'])]:
            if dataset=='W6→7 independent':
                # Shared/additional geography using the very same post-hoc models.
                subsets={'All':new,'Previously represented':new&common,'Additional':new&~common}
            else:subsets={'All':np.ones(len(xt),bool)}
            pp=prediction(mod,cal,xx[cols]);
            for subgroup,mm in subsets.items():
                if not mm.any():continue
                vals=metrics(yy[mm],pp[mm]);brier_comp=np.mean((yy[mm]-ref[mm])**2)
                domainrows.append(dict(model=name,dataset=dataset,geography=subgroup,n_features=len(cols),n_rows=int(mm.sum()),
                                       auc=vals['auc'],brier=vals['brier'],scaled_brier_skill=vals['scaled_brier_skill'],
                                       delta_auc_vs_core=vals['auc']-roc_auc_score(yy[mm],ref[mm]),
                                       brier_improvement_vs_core=brier_comp-vals['brier'],
                                       status='Exploratory, with later outcomes used only for evaluation'))
    pd.DataFrame(domainrows).to_csv(tabs/'T11_exploratory_domain_ablation.csv',index=False)
    model_specs={'seed':SEED,'primary_model':'Expanded (34)','fit_period':'Wave 5 predictors, Wave 6 outcome',
       'temporal_test':'Wave 6 predictors, Wave 7 outcome, frozen pipeline',
       'selected_predictors':selected,'algorithm':'CatBoost',
       'hyperparameters':{'iterations':225,'depth':5,'learning_rate':0.055,'l2_leaf_reg':5,'random_seed':SEED,'thread_count':2,'loss_function':'Logloss'},
       'calibration':{'type':'Platt logit mapping','source':'3-fold household-grouped out-of-fold development predictions',
                      'implementation':'sklearn.LogisticRegression(C=1e6,max_iter=250), logits of uncalibrated CatBoost probabilities',
                      'final_estimator':'refit on entire Wave 5 development subset; calibration mapping from out-of-fold predictions'},
       'fitted_calibration_mapping':{'coef':float(models['Expanded (34)'][1].coef_[0][0]),'intercept':float(models['Expanded (34)'][1].intercept_[0])},
       'preprocessing':'median per-feature imputation learned on training folds, indicators for missing numeric values; no test data used to fit preprocessing',
       'selection_rule':'development-only exploratory grouped CV minimum Brier with parsimony tolerance 0.0001; evolved adaptively',
       'calibration_updating_in_temporal_cohort':'No','note':'No trained model weights or licensed respondent records included'}
    (out/'MODEL_SPECIFICATION.json').write_text(json.dumps(model_specs,indent=2))
    (out/'analysis_metadata.json').write_text(json.dumps(dict(analyses='geographic transport, subgroup calibration, attrition, missingness, interval, ablations, IPW',
             bootstrap_repetitions=bootstrap,
             W5_total=len(w5),W5_dev=len(tr),W5_internal=len(hold),W6_all=len(w6),W6_independent=int(new.sum()),
             W6_shared=int((new&common).sum()),W6_additional=int((new&~common).sum()),
             country_code_labels=countrymap,comparison_status='exploratory for ablations and weighting'),indent=2))
    if reference is None:
        note('Diagnostic tables written to the private output directory.')
        return
    frozen = pd.read_csv(reference)
    expected = {"outcome", "strategy", "cohort", "auc"}
    if not expected.issubset(frozen.columns):
        raise ValueError(f"Reference file must include {sorted(expected)}.")
    comparisons=[]
    for co,wco in [('W5 internal','Internal W5→6 test'),('W6 independent households','Temporal W6→7 independent')]:
        matches=frozen[(frozen.outcome=='Any overnight admission')&(frozen.strategy=='Expanded model')&(frozen.cohort==co)]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one expanded-model reference row for {co}.')
        original=matches.iloc[0]
        newrow=perf[(perf.cohort==wco)&(perf.model=='Expanded (34)')].iloc[0]
        comparisons.append(dict(cohort=co,original_auc=original.auc,reproduced_auc=newrow.auc,
          absolute_difference=abs(original.auc-newrow.auc)))
        if not np.isclose(original.auc, newrow.auc, atol=1e-8, rtol=0):
            raise AssertionError(f"Area under the curve differs from the local reference for {co}.")
    pd.DataFrame(comparisons).to_csv(tabs/'T12_frozen_model_reproduction_audit.csv',index=False)
    note('Performance matches the local reference file.')

if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True, help="Private diagnostic output directory")
    cli.add_argument('--reference', type=Path, help="Optional local historical CSV with outcome, strategy, cohort and auc columns")
    cli.add_argument('--private',type=Path,required=True)
    cli.add_argument('--zip6',type=Path,required=True)
    cli.add_argument('--zip7',type=Path,required=True)
    cli.add_argument('--bootstrap',type=int,default=300)
    args=cli.parse_args()
    run(**vars(args))
