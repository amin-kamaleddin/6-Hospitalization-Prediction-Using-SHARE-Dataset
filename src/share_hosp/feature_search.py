"""Development-only feature-set and algorithm search (never touches W6→7 labels).

First stage: 9 initial feature-family configurations × 3 models.
Second stage: 7 fixed refinement configurations × 5 models, restricted to W5
training folds. As the second-stage sets were proposed after examining first-
stage CV scores, this is exploratory model development, not confirmatory testing.
"""
from __future__ import annotations
import time,warnings,gc
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,brier_score_loss,average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from .feature_sets import SETS,SECOND_STAGE
from .modeling import make_pipeline,SEED,MODEL_NAMES

def fold_scores(x,y,groups,sets,algorithms,out:Path,prefix:str):
 folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(x,y,groups))
 out.mkdir(parents=True,exist_ok=True)
 rows=[]
 for name,cols in sets.items():
  for algorithm in algorithms:
   start=time.monotonic()
   for fold,(tr,va) in enumerate(folds,1):
    model=make_pipeline(algorithm,x[cols])
    with warnings.catch_warnings():
     warnings.simplefilter('ignore')
     model.fit(x[cols].iloc[tr],y[tr])
     p=model.predict_proba(x[cols].iloc[va])[:,1]
    rows.append(dict(feature_set=name,algorithm=algorithm,fold=fold,n_predictors=len(cols),n_validation=len(va),
         brier=brier_score_loss(y[va],p),auc=roc_auc_score(y[va],p),ap=average_precision_score(y[va],p)))
    del model,p;gc.collect()
   print('[SEARCH]',prefix,name,algorithm,'seconds',round(time.monotonic()-start,1),flush=True)
   pd.DataFrame(rows).to_csv(out/f'{prefix}_fold_results.csv',index=False)
 foldtab=pd.DataFrame(rows)
 means=foldtab.groupby(['feature_set','algorithm','n_predictors'],as_index=False).agg(
  mean_brier=('brier','mean'),mean_auc=('auc','mean'),mean_ap=('ap','mean'),sd_fold_brier=('brier','std'),sd_fold_auc=('auc','std'))
 means.sort_values(['mean_brier','mean_auc'],ascending=[True,False],inplace=True)
 means.to_csv(out/f'{prefix}_summary.csv',index=False)
 return means

def run(x,y,groups,out:Path,reuse=False):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 if reuse and all((out/n).exists() for n in ['screen_summary.csv','stage2_summary.csv','screen_fold_results.csv','stage2_fold_results.csv']):
  a=pd.read_csv(out/'screen_summary.csv');b=pd.read_csv(out/'stage2_summary.csv')
  if len(a)==len(SETS)*3 and len(b)==len(SECOND_STAGE)*len(MODEL_NAMES):
   print('[SEARCH] Reusing precomputed development-only scores',flush=True)
   return a,b
 a=fold_scores(x,y,groups,SETS,['Logistic Regression','CatBoost','LightGBM'],out,'screen')
 b=fold_scores(x,y,groups,SECOND_STAGE,MODEL_NAMES,out,'stage2')
 return a,b

def select(stage2,epsilon=.00010):
 """Pick simplest within an explicit tolerance of minimum mean CV Brier.

 Epsilon = 0.00010 absolute Brier units, set prior to inspecting untouched
 evaluation cohorts. Complexity counts variables; tied complexity uses AUC.
 This is a pragmatic, non-inferential complexity rule, NOT a 1-SE test.
 """
 top=stage2.sort_values('mean_brier').iloc[0]
 near=stage2[stage2.mean_brier<=top.mean_brier+epsilon].sort_values(
  ['n_predictors','mean_brier','mean_auc'],ascending=[True,True,False])
 chosen=near.iloc[0]
 return str(chosen.feature_set),str(chosen.algorithm),dict(min_brier=float(top.mean_brier),epsilon=epsilon,selected_brier=float(chosen.mean_brier),selected_auc=float(chosen.mean_auc),n_features=int(chosen.n_predictors))
