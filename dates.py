"""Check calendar years and long interview gaps without exporting identifiers."""
import argparse
from pathlib import Path
from country_households import split_data
from share_hosp.feature_timing import baseline_coverscreen,interval_months
import pandas as pd
def run(cache,out):
    out.mkdir(parents=True, exist_ok=True)
    cohorts,labels=split_data(cache)
    cv={w:baseline_coverscreen(cache/'raw',w) for w in (5,6,7)}
    rows=[]
    for name,w in [('W5',5),('W6',6),('Internal',5),('Temporal',6)]:
        d=cohorts[name]
        for j in (w,w+1):
            year=d[['mergeid']].merge(cv[j],on='mergeid',validate='one_to_one').int_year
            rows.append(dict(sample=name,wave=j,first=year.min(),last=year.max(),n=len(year)))
    a=cohorts['Temporal']
    g=interval_months(a,cv[6],cv[7])
    print(pd.DataFrame(rows))
    in_portugal = a.country.map(labels).eq('Portugal')
    print('Of',sum(g>30),'with intervals of 31 months or longer, Portugal contributed',sum(in_portugal & (g>30)))
    pd.DataFrame(rows).to_csv(out/'fieldwork.csv',index=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['cache','out']:ap.add_argument('--'+k,type=Path,required=True)
    run(**vars(ap.parse_args()))
