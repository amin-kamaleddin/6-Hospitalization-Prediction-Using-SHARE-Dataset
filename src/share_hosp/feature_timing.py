"""SHARE interview-month ascertainment and independent-household validation.

Neither follow-up dates nor future outcomes are ever passed into predictor matrices.
The interview interval characterizes the target's OBSERVATION WINDOW only.
"""
from __future__ import annotations
import io,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .modeling import household_id

def baseline_coverscreen(raw:Path,wave:int):
 fn=raw/f'sharew{wave}_rel9-0-0_cv_r.dta'
 return pd.read_stata(fn,columns=['mergeid','int_year','int_month','country'],convert_categoricals=False).drop_duplicates('mergeid')

def future_coverscreen(archive:Path,wave:int):
 name=f'sharew{wave}_rel9-0-0_cv_r.dta'
 with zipfile.ZipFile(archive) as z:
  with z.open(name) as f:
   return pd.read_stata(io.BytesIO(f.read()),columns=['mergeid','int_year','int_month','country'],convert_categoricals=False).drop_duplicates('mergeid')

def interval_months(df,base,follow):
 a=df[['mergeid']].merge(base[['mergeid','int_year','int_month']],on='mergeid',how='left',validate='one_to_one')
 a=a.merge(follow[['mergeid','int_year','int_month']],on='mergeid',how='left',suffixes=('_base','_follow'),validate='one_to_one')
 cols=['int_year_base','int_month_base','int_year_follow','int_month_follow']
 for c in cols:a[c]=pd.to_numeric(a[c],errors='coerce')
 valid=a.int_year_base.between(2000,2030)&a.int_year_follow.between(2000,2030)&a.int_month_base.between(1,12)&a.int_month_follow.between(1,12)
 gap=((a.int_year_follow-a.int_year_base)*12+(a.int_month_follow-a.int_month_base)).where(valid)
 return gap.to_numpy()

def no_previous_wave_household(df,cv_base):
 early=set(household_id(cv_base));return (~household_id(df).isin(early)).to_numpy()

def later_inpatient_nights(df,wave,raw=None,archive=None):
 if raw is not None:
  target=pd.read_stata(Path(raw)/f'sharew{wave}_rel9-0-0_hc.dta',columns=['mergeid','hc014_'],convert_categoricals=False)
 else:
  with zipfile.ZipFile(archive) as z:
   with z.open(f'sharew{wave}_rel9-0-0_hc.dta') as f:
    target=pd.read_stata(io.BytesIO(f.read()),columns=['mergeid','hc014_'],convert_categoricals=False)
 joined=df[['mergeid']].merge(target.drop_duplicates('mergeid'),on='mergeid',how='left',validate='one_to_one')
 nights=pd.to_numeric(joined.hc014_,errors='coerce').astype(float)
 nights=nights.mask((nights<0)|(nights>365))
 # Valid 'no hospitalization' is 0 nights irrespective of HC014 skip pattern.
 nights=np.where(df.future_hc012_.eq(5).to_numpy(),0.,nights.to_numpy())
 return np.asarray(nights,dtype=float)

def high_burden_outcome(df,nights,min_nights=7):
 # If a stay was reported but its duration is unknown, the burden outcome
 # cannot be classified. Exclude that observation from this secondary analysis.
 valid=np.isfinite(nights)&df.future_hc012_.isin([1,5]).to_numpy()
 y=np.asarray(nights>=min_nights,dtype=np.int8)
 return y,valid
