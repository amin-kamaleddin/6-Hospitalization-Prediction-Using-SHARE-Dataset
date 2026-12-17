"""Outcome-blinded feature processing, household splits, and leakage-safe models.

Models use prespecified hyperparameters, NOT a post-hoc search on the test set.
Model selection occurs only via household-grouped development-set CV.
"""
from __future__ import annotations

import gc
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

SEED = 20261007
CATEGORICAL = ["country", "dn014_", "ho002_", "ho036_", "cohort_wave"]
HOUSEHOLD = ["living_alone", "hhsize", "dn014_", "ch001_", "age_squared"]
SOCIOECONOMIC = ["ho002_", "ho036_", "hnetw", "ft002_", "ft015_"]
UNSAFE = {"mergeid", "row_id", "future_hc012_", "future_hc013_",
          "target", "household_id", "is_test", "implicat"}
OUTCOME_COLUMNS = {"any": "future_hc012_", "recurrent": "future_hc013_"}


def household_id(df: pd.DataFrame) -> pd.Series:
    """Permanent household ID from SHARE mergeid; shared by family members and waves."""
    return df["mergeid"].astype(str).str.rsplit("-", n=1).str[0]


def add_households(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["household_id"] = household_id(df)
    return out


def label(df: pd.DataFrame, outcome: str) -> np.ndarray:
    if outcome == "any":
        valid = df["future_hc012_"].isin([1, 5])
        if not valid.all():
            raise ValueError("Invalid any-hospitalization outcome values")
        return df["future_hc012_"].eq(1).to_numpy(dtype=np.int8)
    if outcome == "recurrent":
        valid = df["future_hc013_"].notna() & df["future_hc013_"].ge(0)
        if not valid.all():
            raise ValueError("Invalid recurrent-hospitalization outcome values")
        return df["future_hc013_"].ge(2).to_numpy(dtype=np.int8)
    raise ValueError(outcome)


def split_households(df: pd.DataFrame, seed: int = SEED) -> tuple[set[str], set[str]]:
    """One fixed 80/20-ish, stratified GROUP partition from the pooled primary arm.

    All other arms inherit the same household assignment. Outcome labels enter
    split stratification only, never feature transformations.
    """
    groups = household_id(df)
    y = label(df, "any")
    strata = df["cohort_wave"].astype(str) + "_" + pd.Series(y, index=df.index).astype(str)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, te = next(splitter.split(np.zeros(len(df)), strata, groups))
    train_hh = set(groups.iloc[tr])
    test_hh = set(groups.iloc[te])
    assert not train_hh.intersection(test_hh)
    return train_hh, test_hh


def tier_exclusions(cols: list[str], tier: str) -> set[str]:
    extended = {c for c in cols if c.startswith("ph006d")}
    extended.update(c for c in cols if c.startswith("symptom_") or c == "casp")
    if tier == "A":
        return extended | set(HOUSEHOLD) | set(SOCIOECONOMIC)
    if tier == "B":
        return extended | set(SOCIOECONOMIC)
    if tier == "C":
        return extended
    if tier == "D":
        return set()
    raise ValueError(f"Unknown feature tier: {tier}")


def get_x(df: pd.DataFrame, tier: str = "D") -> pd.DataFrame:
    """Build outcome-blind model matrix. Never include future utilization columns.

    The original Tier A-D definitions are retained. Single-implicate SHARE
    imputations are used; multiple-imputation uncertainty is not propagated.
    """
    banned = UNSAFE | tier_exclusions(df.columns.tolist(), tier)
    columns = [c for c in df.columns if c not in banned and not c.startswith("future_")]
    # Baseline hospitalized is a legitimate predictor, not a future target.
    X = df[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    # SHARE Release Guide 9.0.0, p.17: all negative answers are missing
    # EXCEPT monetary amounts, for which only numbers below -9,999,990
    # denote missing values. This includes -4,-5,-7 and -91..-99.
    monetary = {"thinc", "thinc2", "hnetw"}
    for c in X.columns:
        if c in monetary:
            X[c] = X[c].mask(X[c] < -9999990)
        else:
            X[c] = X[c].mask(X[c] < 0)
    # Money can be substantively negative; use signed log for stable LR.
    for c in ["thinc", "thinc2", "hnetw"]:
        if c in X.columns:
            raw = pd.to_numeric(df[c], errors="coerce")
            raw=raw.mask(raw < -9999990)
            X[c] = np.sign(raw) * np.log1p(raw.abs())
    if any(c in X for c in OUTCOME_COLUMNS.values()):
        raise AssertionError("Future outcomes have entered the predictor matrix!")
    return X


class CatBoostWrapper(ClassifierMixin, BaseEstimator):
    """sklearn 1.8 compatible estimator wrapper around CatBoost's native API.

    Avoids CatBoost 1.2.x inherited sklearn-tag incompatibilities while
    preserving its exact training parameters and unweighted probabilities.
    """
    def __init__(self, iterations=225, depth=5, learning_rate=.055, l2_leaf_reg=5,
                 random_seed=SEED, thread_count=2):
        self.iterations=iterations
        self.depth=depth
        self.learning_rate=learning_rate
        self.l2_leaf_reg=l2_leaf_reg
        self.random_seed=random_seed
        self.thread_count=thread_count

    def fit(self, X, y):
        self.model_=CatBoostClassifier(iterations=self.iterations,depth=self.depth,
                 learning_rate=self.learning_rate,l2_leaf_reg=self.l2_leaf_reg,
                 loss_function="Logloss", thread_count=self.thread_count,
                 random_seed=self.random_seed, verbose=False, allow_writing_files=False)
        self.model_.fit(X,y)
        self.classes_=np.asarray([0,1])
        self.n_features_in_=X.shape[1]
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X).astype(int).ravel()


def build_estimator(name: str, n: int = 1) -> object:
    # No class weighting or resampling: needed for interpretable event probabilities.
    if name == "Logistic Regression":
        return LogisticRegression(C=0.4, solver="lbfgs", max_iter=450,
                                  tol=1e-4, random_state=SEED)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=120 if n == 1 else 250,
                        min_samples_leaf=18, max_depth=12, max_features="sqrt",
                        n_jobs=2, random_state=SEED)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=180 if n == 1 else 320, max_depth=3,
                        learning_rate=.065, subsample=.85, colsample_bytree=.85,
                        min_child_weight=9, reg_lambda=3, tree_method="hist",
                        n_jobs=2, random_state=SEED, eval_metric="logloss")
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=220 if n == 1 else 380, num_leaves=17,
                        learning_rate=.045, min_child_samples=70, reg_lambda=2.,
                        n_jobs=2, verbosity=-1, random_state=SEED)
    if name == "CatBoost":
        return CatBoostWrapper(iterations=225 if n == 1 else 380, depth=5,
                        learning_rate=.055, l2_leaf_reg=5,
                        thread_count=2, random_seed=SEED)
    raise ValueError(name)


MODEL_NAMES = ("Logistic Regression", "Random Forest", "XGBoost",
               "CatBoost", "LightGBM")


def make_pipeline(name: str, X: pd.DataFrame, fidelity: int = 1) -> Pipeline:
    cats = [c for c in X.columns if c in CATEGORICAL]
    nums = [c for c in X.columns if c not in CATEGORICAL]
    num_steps = [("imputer", SimpleImputer(strategy="median",
                                            add_indicator=True, keep_empty_features=True))]
    if name == "Logistic Regression":
        num_steps.append(("scaler", StandardScaler()))
    pre = ColumnTransformer([
        ("numeric", Pipeline(num_steps), nums),
        ("nominal", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value=-999)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cats),
    ], remainder="drop", sparse_threshold=0.0)
    return Pipeline([("preprocessor", pre), ("model", build_estimator(name, fidelity))])


def grouped_cv(y: np.ndarray, groups: np.ndarray, k: int = 3):
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(y)), y, groups))


def grouped_cv_model_scores(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                            models=MODEL_NAMES, k: int = 3) -> list[dict]:
    res = []
    folds = grouped_cv(y, groups, k)
    for name in models:
        fold_auc = []
        for i, (tr, va) in enumerate(folds):
            model = make_pipeline(name, X)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X.iloc[tr], y[tr])
            pred = model.predict_proba(X.iloc[va])[:, 1]
            fold_auc.append(float(roc_auc_score(y[va], pred)))
            del model, pred
            gc.collect()
        res.append({"model": name, "mean_cv_auc": float(np.mean(fold_auc)),
                    "sd_cv_auc_descriptive": float(np.std(fold_auc, ddof=1)),
                    "fold_aucs": fold_auc})
    return res


def group_crossfit_calibration(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                               model_name: str, k: int = 3):
    """Fit calibration on group-OOF predictions; no held-out rows participate.

    Platt logit scale recalibration uses raw scores, not class-rebalanced
    probabilities. On a new test set, uses final model trained on full development.
    """
    oof = np.full(len(y), np.nan)
    for tr, va in grouped_cv(y, groups, k):
        pipe = make_pipeline(model_name, X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X.iloc[tr], y[tr])
        oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
        del pipe
        gc.collect()
    if not np.isfinite(oof).all():
        raise ValueError("Calibration out-of-fold predictions incomplete")
    xlogits = logit(np.clip(oof, 1e-6, 1-1e-6)).reshape(-1,1)
    calibrator = LogisticRegression(C=1e6, max_iter=250)
    calibrator.fit(xlogits, y)
    return calibrator, oof


def apply_calibration(calibrator, raw_predictions: np.ndarray) -> np.ndarray:
    return np.clip(calibrator.predict_proba(
        logit(np.clip(raw_predictions, 1e-6, 1-1e-6)).reshape(-1, 1))[:, 1],
        1e-8, 1-1e-8)


def calibration_intercept_slope(y, p):
    z = logit(np.clip(np.asarray(p), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    fit = LogisticRegression(C=1e8, max_iter=300)
    fit.fit(z, y)
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def metrics(y, p, training_prevalence):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p), 1e-8, 1 - 1e-8)
    intercept, slope = calibration_intercept_slope(y,p)
    k = max(1,int(np.ceil(0.2 * len(y))))
    high = np.argpartition(p, -k)[-k:]
    return dict(n=int(len(y)), events=int(y.sum()), prevalence=float(y.mean()),
                auc=float(roc_auc_score(y,p)), auprc=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)), log_loss=float(log_loss(y,p)),
                constant_brier=float(brier_score_loss(y,np.full(len(y),training_prevalence))),
                brier_skill=float(1-brier_score_loss(y,p)/brier_score_loss(y,np.full(len(y),training_prevalence))),
                calibration_intercept=intercept, calibration_slope=slope,
                top20_event_capture=float(y[high].sum()/max(y.sum(),1)),
                top20_ppv=float(y[high].mean()))


def cluster_auc_bootstrap(y, p, groups, *, repeats=400, seed=SEED):
    """Cluster-resampled percentile interval, with household bootstrap weights."""
    y=np.asarray(y);p=np.asarray(p)
    _,inv=np.unique(np.asarray(groups),return_inverse=True)
    n=int(inv.max())+1
    rng=np.random.default_rng(seed)
    dist=[]
    for _ in range(repeats):
        counts=np.bincount(rng.integers(0,n,size=n),minlength=n)
        w=counts[inv]
        if np.unique(y[w>0]).size==2:
            dist.append(roc_auc_score(y,p,sample_weight=w))
    return [float(np.quantile(dist,.025)),float(np.quantile(dist,.975))]


def paired_cluster_auc_delta(y, p_a, p_b, groups, *, repeats=400, seed=SEED):
    """Paired household-cluster bootstrap for AUC(A)-AUC(B) on same people."""
    y=np.asarray(y);pa=np.asarray(p_a);pb=np.asarray(p_b)
    assert len(y)==len(pa)==len(pb)==len(groups)
    _,inv=np.unique(np.asarray(groups),return_inverse=True)
    n=int(inv.max())+1
    rng=np.random.default_rng(seed)
    dist=[]
    for _ in range(repeats):
        counts=np.bincount(rng.integers(0,n,size=n),minlength=n)
        w=counts[inv]
        if np.unique(y[w>0]).size==2:
            dist.append(roc_auc_score(y,pa,sample_weight=w)-roc_auc_score(y,pb,sample_weight=w))
    observed=float(roc_auc_score(y,pa)-roc_auc_score(y,pb))
    return {"delta_auc": observed, "ci_low": float(np.quantile(dist,.025)),
            "ci_high":float(np.quantile(dist,.975)),
            "note":"Exploratory paired group-bootstrap contrast; no confirmatory p-value"}


def calibration_bins(y, p, n_bins=10):
    df=pd.DataFrame({"y":y,"p":p})
    # equal-frequency deciles; duplicates='drop' for constant predictions
    df["bin"]=pd.qcut(df.p.rank(method="first"),q=n_bins,labels=False,duplicates="drop")
    return df.groupby("bin",observed=True).agg(n=("y","size"),observed=("y","mean"),predicted=("p","mean")).reset_index()
