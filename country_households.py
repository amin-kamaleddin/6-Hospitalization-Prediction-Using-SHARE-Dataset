"""Summarize country composition and household sizes in the SHARE cohorts.

Use a private cache created by stage_private.py.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

def split_data(cache):
    baseline, cover = {}, {}
    for w in (5,6):
        d=pd.read_pickle(cache / f'processed/w{w}_shared.pkl')[['mergeid','country','gender','future_hc012_']].copy()
        d.attrs.clear()
        assert d.future_hc012_.isin([1,5]).all() and d.gender.isin([1,2]).all()
        assert d.mergeid.is_unique and d.country.notna().all()
        d['grp']=d.mergeid.str.rsplit('-',n=1).str[0]
        d['event']=d.future_hc012_.eq(1).astype(np.int8)
        cv=cache / f'raw/sharew{w}_rel9-0-0_cv_r.dta'
        cc=pd.read_stata(cv,columns=['mergeid',f'hhid{w}','country','firstwave_hh'],convert_categoricals=False)
        cc.rename(columns={f'hhid{w}':'current_hh'},inplace=True)
        cc['grp']=cc.mergeid.str.rsplit('-',n=1).str[0]
        assert cc.groupby('current_hh').grp.nunique().max()==1
        cover[w]=cc
        baseline[w]=d.merge(cc,on=['mergeid','grp','country'],how='left',validate='one_to_one')
        assert baseline[w].current_hh.notna().all()
    with pd.read_stata(cv, iterator=True) as reader:
        countries={int(k):str(v) for k,v in reader.value_labels()['country'].items()}
    d=baseline[5]
    tr,te=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=20261007).split(d,d.event,d.grp))
    assert not set(d.grp.iloc[tr]) & set(d.grp.iloc[te])
    new=~baseline[6].grp.isin(cover[5].grp)
    later=baseline[6].loc[new]
    shared=later.country.isin(d.country)
    cohorts={'W5':d,'Development':d.iloc[tr],'Internal':d.iloc[te],
             'W6':baseline[6],'Temporal':later,'Shared':later[shared],'Additional':later[~shared]}
    assert not set(later.grp).intersection(cover[5].grp)
    for parent, first, second in [('W5', 'Development', 'Internal'),
                                  ('Temporal', 'Shared', 'Additional')]:
        whole, a, b = (cohorts[key] for key in [parent, first, second])
        assert not whole.empty and not a.empty and not b.empty
        assert len(whole) == len(a) + len(b)
        assert whole.event.sum() == a.event.sum() + b.event.sum()
        assert set(whole.mergeid) == set(a.mergeid).union(b.mergeid)
    return cohorts,countries

def analyze(cache,out):
    out.mkdir(exist_ok=True,parents=True)
    cohorts,countries=split_data(cache)
    by_country=[]
    household=[]
    for cohort,a in cohorts.items():
        for code,b in a.groupby('country'):
            row=dict(cohort=cohort,country=countries[int(code)],n=len(b),pct=100*len(b)/len(a))
            if len(b)>=20:
                row.update(female=int((b.gender==2).sum()),male=int((b.gender==1).sum()),
                           female_pct=100*b.gender.eq(2).mean(),events=int(b.event.sum()),event_pct=100*b.event.mean())
            by_country.append(row)
        g=a.groupby('grp').event
        sizes=g.size()
        ht=g.mean()
        hh=dict(cohort=cohort,n=len(a),female=int((a.gender==2).sum()),male=int((a.gender==1).sum()),
                female_pct=100*a.gender.eq(2).mean(),events=int(a.event.sum()),
                event_pct=100*a.event.mean(),hh_weighted_event_pct=100*ht.mean(),
                n_groups=len(sizes),one=int((sizes==1).sum()),two=int((sizes==2).sum()),
                three_plus=int((sizes>=3).sum()),pct_one=100*(sizes==1).mean(),pct_two=100*(sizes==2).mean(),
                pct_three_plus=100*(sizes>=3).mean(),mean_size=sizes.mean(),max_size=sizes.max(),
                persons_in_multi_pct=100*sizes[sizes>1].sum()/len(a),
                current_hh=a.current_hh.nunique(),groups_multiple_current_hh=a.groupby('grp').current_hh.nunique().gt(1).sum())
        household.append(hh)
    pd.DataFrame(by_country).sort_values(['cohort','country']).to_csv(out/'country_composition.csv',index=False)
    pd.DataFrame(household).to_csv(out/'household_composition.csv',index=False)
    rows=[]
    for code in sorted(set(cohorts['Temporal'].country)|set(cohorts['W5'].country),key=countries.get):
        row={'country':countries[int(code)]}
        for name in ('Development','Internal','Temporal'):
            a=cohorts[name]
            b=a.loc[a.country==code]
            pct=100*len(b)/len(a)
            pct_text='<0.1%' if pct < 0.1 else f'{pct:.1f}%'
            row[name]=f'{len(b):,} ({pct_text})' if len(b) else '0'
            row[name+'_female']=f'{int((b.gender==2).sum()):,} ({100*b.gender.eq(2).mean():.1f}%)' if len(b)>=20 else ''
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'country_short.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    analyze(**vars(parser.parse_args()))
