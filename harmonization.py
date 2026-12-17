"""Cross-wave measurement sensitivity and checks of sample timing and exclusions.

Use a private cache created by stage_private.py and the output directory
of analysis.py to cross-check the refitted models against local estimates.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from analysis import (SPECS, FUN, SEED, label, household_id, baseline_coverscreen,
                      no_previous_wave_household, interval_months, feature_matrix,
                      trained, prediction, replicate, summarize, check_split,
                      check_later_performance)

IADL_LABELS = ["using a map in a strange place", "preparing a hot meal",
              "shopping for groceries", "telephone calls", "taking medications",
              "doing work around the house or garden", "managing money",
              "leaving the house independently/accessing transportation",
              "doing personal laundry"]

def source(raw, w, module):
    return raw / f"sharew{w}_rel9-0-0_{module}.dta"

def audit_counts(raw,w,d):
    a = pd.read_stata(source(raw,w,"gv_imputations"),
        columns=["mergeid","implicat","age"],convert_categoricals=False)
    b = pd.read_stata(source(raw,w+1,"hc"),
        columns=["mergeid","hc012_","hc013_"],convert_categoricals=False)
    j = a.loc[(a.implicat==1)&a.age.ge(50)].merge(b,on="mergeid",how="left",
            validate="one_to_one",indicator=True)
    matched = j._merge.eq("both")
    bad_flag = matched & ~j.hc012_.isin([1,5])
    bad_count = j.hc012_.eq(1) & ~j.hc013_.ge(1)
    included = matched & ~bad_flag & ~bad_count
    assert set(j.loc[included,"mergeid"])==set(d.mergeid)
    assert (bad_count & j.hc013_.gt(0)).sum()==0
    return dict(baseline=w,eligible=len(j),unmatched=(~matched).sum(),
                invalid_HC012=bad_flag.sum(),yes_invalid_HC013=bad_count.sum(),
                yes_zero_count=(bad_count & j.hc013_.eq(0)).sum(),
                yes_missing_or_nonresponse=(bad_count & ~j.hc013_.eq(0)).sum(),
                included=included.sum())

def measurements(raw,w,d):
    fn = source(raw,w,"ph")
    with pd.read_stata(fn,iterator=True) as r:
        names=r.variable_labels()
    items = [f"ph049d{i}" for i in range(7,14 if w==5 else 16)]
    assert [names[k] for k in items] == ["Difficulties: "+s for s in IADL_LABELS[:len(items)]]
    assert ("ph049d14" in names)==(w==6) and ("ph049d15" in names)==(w==6)
    illness = [k for k in names if k.startswith("ph006d") and k!="ph006dno"]
    assert ("ph006d21" in illness)==(w==6)
    if w==6: assert "chronic kidney disease" in names["ph006d21"].lower()
    ph = pd.read_stata(fn,columns=["mergeid"]+items+illness,convert_categoricals=False)
    j = d[["mergeid","iadl","chronic"]].merge(ph,on="mergeid",how="left",validate="one_to_one")
    assert j.mergeid.tolist()==d.mergeid.tolist()
    raw_items=j[items]
    valid=raw_items.isin([0,1]).all(axis=1)
    # Validate both system missing values and every special code before recoding.
    assert valid.equals(j.iadl.ge(0))
    assert (raw_items.loc[~valid].eq(j.loc[~valid,"iadl"],axis=0) |
            (raw_items.loc[~valid].isna() & j.loc[~valid,"iadl"].isna().to_numpy()[:,None])).all().all()
    assert (j.iadl[valid]==raw_items.loc[valid].sum(axis=1)).all()
    seven = raw_items[items[:7]].sum(axis=1).where(valid)
    change=j.iadl.where(valid)-seven
    if w==5: assert change.fillna(0).eq(0).all()
    # Check the wave-specific generated disease count and only subtract a
    # reported CKD indication when source indicators reproduce that count.
    all_diseases=j[illness]
    agrees=all_diseases.isin([0,1]).all(axis=1)&all_diseases.eq(1).sum(axis=1).eq(j.chronic)
    subtract=agrees&j.ph006d21.eq(1) if w==6 else pd.Series(False,index=j.index)
    return pd.DataFrame(dict(seven=seven,change=change,subtract=subtract,agrees=agrees,
                           ckd=j.ph006d21.eq(1) if w==6 else False))

def run(cache,out):
    out.mkdir(exist_ok=True,parents=True)
    raw=cache/"raw"
    d={w:pd.read_pickle(cache/"processed"/f"w{w}_shared.pkl").reset_index(drop=True) for w in (5,6)}
    cuts=[audit_counts(raw,w,d[w]) for w in (5,6)]
    cv={w:baseline_coverscreen(raw,w) for w in (5,6,7)}
    tests={w:measurements(raw,w,d[w]) for w in (5,6)}
    groups=household_id(d[5]).to_numpy()
    y5=label(d[5],"any")
    dev,hold=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(d[5],y5,groups))
    new=np.flatnonzero(no_previous_wave_household(d[6],cv[5]))
    check_split(dev, hold, groups, household_id(d[6].iloc[new]).to_numpy())
    timing=[]
    for sample,w,idx in [("W5 full",5,np.arange(len(d[5]))),("Development",5,dev),
                         ("Internal",5,hold),("W6 full",6,np.arange(len(d[6]))),("Later",6,new)]:
        f=d[w].iloc[idx].reset_index(drop=True)
        measure=tests[w].iloc[idx]
        gap=interval_months(f,cv[w],cv[w+1])
        assert np.isfinite(gap).all()
        q0,q1,q2,q3,q4=np.percentile(gap,[0,25,50,75,100])
        timing.append(dict(sample=sample,n=len(f),events=label(f,"any").sum(),
            min_month=q0,q1_month=q1,median_month=q2,q3_month=q3,max_month=q4,
            gap_12_17=((gap>=12)&(gap<18)).sum(),gap_18_23=((gap>=18)&(gap<24)).sum(),
            gap_24_30=((gap>=24)&(gap<=30)).sum(),gap_31_plus=(gap>30).sum(),
            valid_iadl=measure.seven.notna().sum(),missing_iadl=measure.seven.isna().sum(),
            changed_iadl=measure.change.gt(0).sum(),iadl_lower_by_one=measure.change.eq(1).sum(),
            iadl_lower_by_two=measure.change.eq(2).sum(),ckd=measure.ckd.sum() if w==6 else None,
            count_verified=measure.agrees.sum(),changed_chronic=measure["subtract"].sum() if w==6 else None))
    for name,rows in [("timing_measurement",timing),("hc013_exclusions",cuts)]:
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    x=feature_matrix(d[5]).iloc[dev].reset_index(drop=True)
    later=d[6].iloc[new].reset_index(drop=True)
    obs=feature_matrix(later)
    y=label(later,"any")
    hh=household_id(later).to_numpy()
    assert not set(hh).intersection(groups)
    m=tests[6].iloc[new].reset_index(drop=True)
    seven=obs.assign(iadl_limitations=m.seven)
    both=seven.assign(chronic_conditions=seven.chronic_conditions-m["subtract"].astype(float))
    specs={"Expanded":SPECS["Expanded"],"Core":SPECS["Core"],"CoreMinusFunction":SPECS["Function"],
           "ExpandedMinusFunction":[k for k in SPECS["Expanded"] if k not in FUN]}
    variants={"Original":obs,"SevenIADL":seven,"SevenIADL_and_CKD_adjusted":both}
    estimates={}
    for name,cols in specs.items():
        fit,cal=trained(x[cols],y5[dev],groups[dev],"CatBoost")
        for tag,xx in variants.items():
            p=prediction(fit,cal,xx[cols])
            estimates[(name,tag)]=p
            print(name,tag,len(y),roc_auc_score(y,p),p.mean(),flush=True)
        if "MinusFunction" in name:
            assert np.array_equal(estimates[(name,"Original")],estimates[(name,"SevenIADL")])
    reference_path = out / "performance.csv"
    if reference_path.is_file():
        reference = pd.read_csv(reference_path)
        for name in ("Expanded", "Core"):
            check_later_performance(reference, name, y, estimates[name, "Original"])
    # Use the same random draws as the main analysis for the independent sample.
    draws=replicate(y,estimates,hh,SEED+1)
    store={key:draws[:,i] for i,key in enumerate(estimates)}
    perf=[]; diff=[]
    for (name,tag),pp in estimates.items():
        perf.append(dict(model=name,variant=tag,n=len(y),predicted=pp.mean(),
                         observed=y.mean(),**summarize(store[name,tag])))
        if tag!="Original":
            diff.append(dict(first=name,variant_first=tag,second=name,variant_second="Original",
                 **summarize(store[name,tag]-store[name,"Original"])))
        if name in ["Core","Expanded"]:
            alt=name+"MinusFunction"
            diff.append(dict(first=name,variant_first=tag,second=alt,variant_second=tag,
                 **summarize(store[name,tag]-store[alt,tag])))
    for name,rows in [("harmonized_performance",perf),("harmonized_comparisons",diff)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    run(**vars(ap.parse_args()))
