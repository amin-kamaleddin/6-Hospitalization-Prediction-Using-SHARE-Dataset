"""Build the private SHARE release 9.0.0 predictor and outcome cohorts.

Wave 5 respondents interviewed in 2013 link to Wave 6 in 2015.
Wave 6 respondents link to Wave 7 interviews in 2017–2019.
Hospitalization covers the 12 months preceding the follow-up interview.
The first imputation implicate is joined by persistent respondent ID.
Use stage_private.py to construct both harmonized cohorts.
"""

import os
import pandas as pd
import numpy as np
from functools import reduce
from pathlib import Path


def read_selected_stata(file_name, patterns):
    """Read requested variables from the private staging directory."""
    folder = os.environ.get("SHARE_DATA_DIR")
    if not folder:
        raise RuntimeError("Run stage_private.py or set SHARE_DATA_DIR to a private directory.")
    file_path = Path(folder).expanduser() / file_name
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing staged SHARE module: {file_name}")

    with pd.read_stata(file_path, iterator=True) as reader:
        available = list(reader.variable_labels().keys())

    selected = []

    for p in patterns:
        if p == "mergeid":
            selected.append("mergeid")
            continue

        if p in available:
            selected.append(p)

        else:
            matched = [
                c for c in available
                if c.startswith(p)
            ]
            selected.extend(matched)

    selected = sorted(set(selected))

    if "mergeid" not in selected:
        raise ValueError(f"mergeid missing in {file_name}")

    df = pd.read_stata(
        file_path,
        columns=selected,
        convert_categoricals=False
    )

    if file_name.endswith("gv_imputations.dta") and "implicat" in df.columns:
        df = df[df["implicat"] == 1].copy()

    if df["mergeid"].duplicated().sum() > 0:
        df = df.drop_duplicates("mergeid", keep="first").copy()

    return df

# ============================================================
# 3. COHORT BUILDER
# ============================================================

def build_cohort(pred_wave, target_wave, intersection_only):
    """Link baseline predictors to the next interview's hospitalization outcome.

    Use intersection_only=True for a common feature set across baseline waves.
    """
    # Wave-specific variable names. SHARE renumbers some items between
    # waves (the 03x -> 6xx pattern), so the same construct has a different
    # name depending on the predictor wave. Both pairs were verified against
    # the actual Stata labels: br023_/br623_ = "How often six or more drinks
    # last 3 months", ho036_/ho636_ = "Type of building". They are renamed to
    # the Wave 5 spelling to align the two predictor sets.
    BR_SIXPLUS_VAR = "br023_" if pred_wave == 5 else "br623_"
    HO_BUILDING_VAR = "ho036_" if pred_wave == 5 else "ho636_"

    # br024_/br035_ (drinking problem) and the whole cs.dta / mc.dta modules
    # exist only in Wave 5 -- SHARE rotates modules between waves. When
    # pooling two predictor waves the feature space must be identical across
    # cohorts, otherwise "missing because this wave never asked it" is
    # perfectly confounded with the cohort indicator, so they are dropped.
    W5_ONLY_BR_VARS = [] if intersection_only or pred_wave != 5 else ["br024_", "br035_"]

    # ============================================================
    # 1. FRAMEWORK VARIABLES - PREDICTOR WAVE (parameterised)
    # ============================================================

    file_vars = {
        f"sharew{pred_wave}_rel9-0-0_br.dta": [
            "mergeid",
            "br015_",
            "br016_",
            BR_SIXPLUS_VAR,   # W5 br023_ / W6 br623_ -- same question, renumbered
            *W5_ONLY_BR_VARS,  # br024_/br035_: W5-only, dropped when pooling
            # br040_ excluded -- not available in Wave 5, no common substitute
        ],

        f"sharew{pred_wave}_rel9-0-0_gv_health.dta": [
            "mergeid",
            "adl",
            "iadl",
            "mobility",
            "bmi",
            "loneliness",
            "cf008tot",
            "cf016tot",   # delayed recall score (novel - gap from memory is meaningful)
            "casp",       # quality of life scale
        ],

        f"sharew{pred_wave}_rel9-0-0_gv_imputations.dta": [
            "mergeid",
            "implicat",
            "gali",
            "chronic",
            "phinact",
            "orienti",
            "fluency",
            "numeracy",
            "memory",
            "eurod",
            "sphus",
            "reading",
            "writing",
            "internet",
            "pcskill",
            "age",
            "gender",
            "thinc",
            "thinc2",    # total household net income version B
            "hnetw",     # household net worth - wealth matters more than income for retirees
            "yedu",
            "isced",
            "fruit",
            "meat",
            "dairyp",
            "legeggs",
            "esmoked",

            # Excluded from main modelling dataset due to potential
            # contemporaneous/post-outcome healthcare-use leakage:
            # "inpat6_f",
            # "outpa6_f",
            # "drugs6_f",
        ],

        # gv_networks.dta excluded -- does not exist for Wave 5.

        f"sharew{pred_wave}_rel9-0-0_hc.dta": [
            "mergeid",
            "hc012_",
            "hc013_",
            "hc014_",
            "hc602",
        ],

        f"sharew{pred_wave}_rel9-0-0_ph.dta": [
            "mergeid",
            "ph084_",
            "ph085_",
            "ph089d",
            # ph082_ excluded -- not available in Wave 5
            # ph059d excluded -- not available in Wave 5
            "ph065_",    # lost weight in last 12 months
            "ph066_",    # reason for weight loss
            "ph095_",    # how much weight was lost
            "ph061_",    # health problem limits paid work
            "ph004_",    # has a chronic or long-term health problem
            "ph048d",    # difficulty with physical activities (prefix match)
            "ph011d",    # specific drug categories (prefix match)
            "ph006d",    # doctor-diagnosed conditions (prefix match): heart attack,
                         # high blood pressure, diabetes, chronic lung disease,
                         # cancer, stroke, hip fracture, and so on.
                         # ph006d21 is not in Wave 5 -- prefix match naturally
                         # returns 18 flags here instead of Wave 6's 19.
        ],

        f"sharew{pred_wave}_rel9-0-0_ac.dta": [
            "mergeid",
            "ac014_",
            "ac015_",
            "ac019_",
            "ac035d4",   # attended educational course in past 12 months
            "ac035d8",   # read books or newspapers in past 12 months
            "ac035d9",   # did word or number games in past 12 months
        ],

        f"sharew{pred_wave}_rel9-0-0_gs.dta": [
            "mergeid",
            "gs006_",
            "gs007_",
            "gs008_",
            "gs009_",
        ],


        f"sharew{pred_wave}_rel9-0-0_ex.dta": [
            "mergeid",
            "ex009_",    # perceived longevity
            "ex026_",    # general trust in other people (0-10)
            "ex029_",    # how often the person prays
        ],

        f"sharew{pred_wave}_rel9-0-0_co.dta": [
            "mergeid",
            "co007_",    # difficulty making ends meet
            "co206_",    # could afford unexpected expense of 1000 without borrowing
        ],

        f"sharew{pred_wave}_rel9-0-0_sp.dta": [
            "mergeid",
            "sp008_",    # gives help to others outside household
            "sp014_",    # looks after grandchildren without parents present
            "sp018_",    # gives regular personal care to someone in household
            "sp020_",    # receives regular personal care from someone in household
        ],

        f"sharew{pred_wave}_rel9-0-0_ep.dta": [
            "mergeid",
            "ep064d",    # reasons for retirement (prefix match - retired due to own ill health)
            "ep027_",    # job is physically demanding
            "ep028_",    # constant time pressure at work
            "ep029_",    # freedom to decide how to do work
            "ep030_",    # have support in difficult situations at work
            "ep031_",    # recognition for work from supervisor
            "ep032_",    # job security
            "ep033_",    # poor prospects for job advancement
            "ep034_",    # salary is adequate
            "ep035_",    # work-related stress affects health
        ],

        # pf.dta excluded -- does not exist for Wave 5 (peak flow measurements).

        f"sharew{pred_wave}_rel9-0-0_dn.dta": [
            "mergeid",
            "dn014_",    # marital status - living alone risk signal
        ],


        f"sharew{pred_wave}_rel9-0-0_ch.dta": [
            "mergeid",
            "ch001_",    # number of children - informal care availability
        ],

        f"sharew{pred_wave}_rel9-0-0_ho.dta": [
            "mergeid",
            "ho002_",    # owner / tenant / rent-free
            HO_BUILDING_VAR,  # W5 ho036_ / W6 ho636_ -- type of building (housing form), NOT urban/rural
                         # gradient, see module docstring. ho037_ (the actual
                         # urban/rural item, "area where respondent lives") is
                         # unavailable in Wave 5, no substitute.
        ],

        f"sharew{pred_wave}_rel9-0-0_ft.dta": [
            "mergeid",
            "ft002_",    # gave financial gift 250+ in last 12 months
            "ft015_",    # received financial gift 250+ in last 12 months
        ],

        f"sharew{pred_wave}_rel9-0-0_cv_r.dta": [
            "mergeid",
            "country",
            "hhsize",    # household size - for living_alone derivation
        ],
    }


    if not intersection_only and pred_wave == 5:
        # Wave-5-exclusive modules, kept only for the single-cohort build.
        file_vars[f"sharew{pred_wave}_rel9-0-0_cs.dta"] = [
            "mergeid", "cs002_", "cs004_", "cs008_",
        ]
        file_vars[f"sharew{pred_wave}_rel9-0-0_mc.dta"] = [
            "mergeid", "mc009_", "mc010_", "mc011_",
            "mc012d3", "mc012d4", "mc013d2", "mc013d6", "mc013d7", "mc013d9",
        ]


    dfs = [
        read_selected_stata(f, cols)
        for f, cols in file_vars.items()
    ]

    master = reduce(
        lambda left, right: pd.merge(
            left,
            right,
            on="mergeid",
            how="outer"
        ),
        dfs
    )

    # ------------------------------------------------------------
    # 3b. HARMONISE WAVE-SPECIFIC SPELLINGS
    # ------------------------------------------------------------
    # SHARE renumbers some items between waves, so the same construct has a
    # different column name depending on the predictor wave. Rename to the
    # Wave 5 spelling so a pooled frame carries ONE column per construct
    # instead of two half-empty ones. Both pairs were verified against the
    # actual Stata labels before being treated as equivalent:
    #   br023_ / br623_ = "How often six or more drinks last 3 months"
    #   ho036_ / ho636_ = "Type of building"
    master = master.rename(columns={"br623_": "br023_", "ho636_": "ho036_"})

    # ------------------------------------------------------------
    # 3c. GUARDS - ASSERT THE CROSS-WAVE MAPPING AT RUNTIME
    # ------------------------------------------------------------
    # Availability across waves was verified
    # once, by hand, against the Stata labels. These three checks re-verify it
    # on every run so a future edit to file_vars (or a new SHARE release that
    # renumbers another item) fails loudly here instead of silently changing
    # what the models are fitted on.

    # (i) Nothing documented as unavailable in Wave 5 may appear.
    if pred_wave == 5:
        w5_unavailable = [
            "social_integration", "sn_scale", "sn_size_w6", "sn_satisfaction",  # gv_networks.dta
            "pf003_", "pf004_",   # pf.dta (peak flow)
            "ph082_",             # polypharmacy
            "br040_",             # units last 7 days
            "ho037_",             # area where respondent lives (urban/rural)
        ]
        leaked = [c for c in w5_unavailable if c in master.columns]
        leaked += [c for c in master.columns if c.startswith("ph059d")]  # mobility aids
        if leaked:
            raise ValueError(
                "Variables documented as unavailable in Wave 5 turned up in the "
                f"merged data: {sorted(leaked)}. Either the wave "
                "mapping is now wrong or file_vars changed -- re-verify against "
                "the Stata labels before trusting this dataset."
            )

    # (ii) The Wave-5-exclusive additions must actually be there when the
    # single-cohort (non-intersection) build asks for them.
    if not intersection_only and pred_wave == 5:
        expected_w5_only = [
            "cs002_", "cs004_", "cs008_",                       # chair stand
            "mc009_", "mc010_", "mc011_", "mc012d3", "mc012d4",  # childhood health/SES
            "mc013d2", "mc013d6", "mc013d7", "mc013d9",
            "br024_", "br035_",                                  # drinking problem
        ]
        missing_w5_only = [c for c in expected_w5_only if c not in master.columns]
        if missing_w5_only:
            raise ValueError(
                f"Wave-5-only additions are missing from the merged data: "
                f"{missing_w5_only}. cs.dta/mc.dta/br.dta did not deliver the "
                "columns this design depends on."
            )

    # (iii) The disease-flag battery must have the documented size: Wave 5
    # carries 18 conditions, Wave 6 carries 19 (the extra one is ph006d21,
    # chronic kidney disease). Checked before the intersection drop below,
    # which is what removes ph006d21 from a pooled build.
    disease_flags = sorted(c for c in master.columns if c.startswith("ph006d"))
    expected_n_flags = 18 if pred_wave == 5 else 19
    if len(disease_flags) != expected_n_flags:
        raise ValueError(
            f"Expected {expected_n_flags} ph006d* disease flags for predictor "
            f"wave {pred_wave}, found {len(disease_flags)}: {disease_flags}"
        )
    print(
        f"[MAPPING GUARDS] wave {pred_wave} -> {target_wave}: "
        f"{len(disease_flags)} disease flags (expected {expected_n_flags}), "
        "unavailable-variable and Wave-5-addition checks passed."
    )

    # ------------------------------------------------------------
    # 3d. AGE >= 50 INCLUSION CRITERION
    # ------------------------------------------------------------
    # SHARE includes younger partners. Eligibility requires a known baseline
    # age of at least 50 years.
    age_before = len(master)
    age_numeric = pd.to_numeric(master["age"], errors="coerce")
    master = master[age_numeric >= 50].copy()
    age_after = len(master)
    print(
        f"[AGE >= 50 FILTER] wave {pred_wave}: {age_before:,} -> {age_after:,} rows "
        f"({age_before - age_after:,} dropped for age < 50 or missing baseline age)"
    )

    if intersection_only:
        # Items fielded in only ONE of the two predictor waves cannot survive
        # into a pooled frame: "this wave never asked it" would otherwise look
        # like ordinary missingness while being perfectly confounded with
        # cohort_wave. ph006d21 (chronic kidney disease) is Wave 6+ only, and
        # hc602/hc602_ is spelled differently across waves (and is dropped as
        # a leakage risk downstream regardless).
        drop_non_shared = [c for c in ["ph006d21", "hc602", "hc602_"] if c in master.columns]
        if drop_non_shared:
            print(f"[INTERSECTION] dropping wave-specific columns: {drop_non_shared}")
            master = master.drop(columns=drop_non_shared)

    # ============================================================
    # 4. DROP EMPTY ROWS
    # ============================================================

    non_empty_cols = [
        c for c in master.columns
        if c not in ("mergeid", "country")
    ]

    before_drop_empty = len(master)

    master = master.dropna(
        axis=0,
        how="all",
        subset=non_empty_cols
    ).copy()

    after_drop_empty = len(master)

    # ============================================================
    # 5. LINK FOLLOW-UP OUTCOMES AND CLEAN BASELINE PREDICTORS
    # ============================================================
    # A valid follow-up outcome is required. Missing baseline utilization
    # measures remain eligible for fold-specific imputation.

    baseline_age_eligible = master[["mergeid", "age", "gender", "chronic", "hc012_"]].copy()
    before_2wave = len(master)

    # 5a. Follow-up responses
    future_raw = read_selected_stata(
        f"sharew{target_wave}_rel9-0-0_hc.dta",
        ["mergeid", "hc012_", "hc013_"],
    )
    future_raw = future_raw.rename(columns={
        "hc012_": "future_hc012_",
        "hc013_": "future_hc013_",
    })

    # 5b. Keep respondents with a follow-up health care record.
    master = master.merge(future_raw, on="mergeid", how="inner")
    after_future_join = len(master)

    if master["mergeid"].duplicated().any():
        raise ValueError(
            f"Duplicate mergeid rows after Wave {target_wave} hc.dta merge. "
            "check read_selected_stata() dedup logic."
        )

    # 5c. Require consistent follow-up responses.
    master["future_hc012_"] = pd.to_numeric(master["future_hc012_"], errors="coerce")
    master["future_hc013_"] = pd.to_numeric(master["future_hc013_"], errors="coerce")

    master.loc[master["future_hc012_"] == 5, "future_hc013_"] = 0

    valid_future_hc = (
        ((master["future_hc012_"] == 5) & (master["future_hc013_"] == 0)) |
        ((master["future_hc012_"] == 1) & (master["future_hc013_"] >= 1))
    )

    before_future_valid = len(master)
    master = master[valid_future_hc].copy()
    after_future_valid = len(master)

    # 5d. Set invalid baseline values to missing without excluding the respondent.
    if "hc012_" not in master.columns:
        raise ValueError("hc012_ not found after merge.")

    if "hc013_" not in master.columns:
        raise ValueError("hc013_ not found after merge.")

    master["hc012_"] = pd.to_numeric(master["hc012_"], errors="coerce")
    master["hc013_"] = pd.to_numeric(master["hc013_"], errors="coerce")

    master.loc[master["hc012_"] == 5, "hc013_"] = 0

    if "hc014_" in master.columns:
        master["hc014_"] = pd.to_numeric(master["hc014_"], errors="coerce")
        master.loc[master["hc012_"] == 5, "hc014_"] = 0

    valid_current_hc = (
        ((master["hc012_"] == 5) & (master["hc013_"] == 0)) |
        ((master["hc012_"] == 1) & (master["hc013_"] >= 1))
    )

    master.loc[~valid_current_hc, ["hc012_", "hc013_"]] = np.nan
    if "hc014_" in master.columns:
        master.loc[~valid_current_hc, "hc014_"] = master.loc[~valid_current_hc, "hc014_"].where(
            master.loc[~valid_current_hc, "hc012_"].notna()
        )

    # Convenience clean binary flag alongside the raw SHARE 1/5 coding.
    master["hospitalized"] = master["hc012_"].map({1: 1.0, 5: 0.0})

    # ============================================================
    # 6. CREATE ph089_total
    # ============================================================

    ph089_yes_cols = [
        "ph089d1",
        "ph089d2",
        "ph089d3",
        "ph089d4",
    ]

    ph089_no_col = "ph089dno"

    ph089_all_cols = ph089_yes_cols + [ph089_no_col]

    missing_ph089_cols = [
        c for c in ph089_all_cols
        if c not in master.columns
    ]

    if len(missing_ph089_cols) > 0:
        raise ValueError(
            f"Missing expected ph089 columns: {missing_ph089_cols}"
        )

    ph089_missing_clean = master[ph089_all_cols].mask(master[ph089_all_cols] < 0)

    mask_all_ph089_missing = (
        ph089_missing_clean
        .isna()
        .all(axis=1)
    )

    mask_no_condition = (
        master[ph089_no_col] == 1
    )

    yes_count = (
        master[ph089_yes_cols]
        .eq(1)
        .sum(axis=1)
    )

    master["ph089_total"] = yes_count.astype(float)

    master.loc[
        mask_no_condition,
        "ph089_total"
    ] = 0

    master.loc[
        mask_all_ph089_missing,
        "ph089_total"
    ] = np.nan

    # ============================================================
    # 6b. KEEP INDIVIDUAL ph089 SYMPTOM FLAGS
    # ============================================================
    # The count (ph089_total) hides which symptom a person has.
    # Keep each symptom as its own 0/1 flag before dropping the raw columns.
    # d1 = falling, d2 = fear of falling, d3 = dizziness or faints, d4 = fatigue.

    symptom_name_map = {
        "ph089d1": "symptom_falling",
        "ph089d2": "symptom_fear_falling",
        "ph089d3": "symptom_dizziness",
        "ph089d4": "symptom_fatigue",
    }

    for raw_col, new_col in symptom_name_map.items():
        raw = master[raw_col].mask(master[raw_col] < 0)
        # 1 if this symptom is selected, 0 if answered-but-not-selected,
        # NaN if this specific item is missing. Building it this way (start from
        # the cleaned raw, set the flag only where answered, then restore NaN)
        # avoids the bug where .eq(1) silently turns a missing value into a
        # false "absent" 0.
        flag = pd.Series(np.nan, index=master.index, dtype=float)
        answered = raw.notna()
        flag[answered] = raw[answered].eq(1).astype(float)
        # If the person answered "none of these", every symptom is genuinely 0
        flag[mask_no_condition] = 0.0
        # If every ph089 answer was missing, the flag stays unknown
        flag[mask_all_ph089_missing] = np.nan
        master[new_col] = flag

    # Optional private diagnostics for checking the symptom coding.
    if os.environ.get("SHARE_PRIVATE_DIAGNOSTICS") == "1":
        print("\n[ph089 symptom flag diagnostic]")
        for raw_col, new_col in symptom_name_map.items():
            print(f"  {raw_col} raw: {master[raw_col].value_counts(dropna=False).to_dict()}")
            print(f"  {new_col}:   {master[new_col].value_counts(dropna=False).to_dict()}")

    # ============================================================
    # 7. DROP RAW ph089 COMPONENT VARIABLES
    # ============================================================

    master = master.drop(
        columns=ph089_all_cols,
        errors="ignore"
    )

    # ============================================================
    # 8. RECODE PAIN VARIABLES
    # ============================================================

    if "ph084_" in master.columns:
        master["ph084_"] = master["ph084_"].replace({
            1: 1,
            5: 0,
            -1: np.nan,
            -2: np.nan,
            -9: np.nan,
        })

    if "ph085_" in master.columns:
        mask_no_pain = (
            (master["ph084_"] == 0) &
            (master["ph085_"].isna())
        )

        master.loc[
            mask_no_pain,
            "ph085_"
        ] = 0

        master["ph085_"] = master["ph085_"].replace({
            -1: np.nan,
            -2: np.nan,
            -9: np.nan,
        })

    master = master.drop(
        columns=["ph084_"],
        errors="ignore"
    )

    # ============================================================
    # 9. DERIVE GRIP VARIABLES
    # ============================================================
    # gs006_/gs007_ = LEFT hand (1st/2nd measurement); gs008_/gs009_ = RIGHT
    # hand (1st/2nd measurement) -- per the actual SHARE variable labels.
    # maxgrip/grip_asymmetry are symmetric functions of the left/right pair,
    # so which one is called "left" vs "right" doesn't change either computed
    # value -- naming corrected here for clarity, not because it changes anything.

    gs_cols = [
        "gs006_",
        "gs007_",
        "gs008_",
        "gs009_",
    ]

    gs_present = [
        c for c in gs_cols
        if c in master.columns
    ]

    if len(gs_present) == 4:
        for c in gs_cols:
            # SHARE release 9.0.0: ALL negative nonfinancial values mean missing.
            master[c] = pd.to_numeric(master[c], errors="coerce").mask(
                lambda values: values.lt(0)
            )

        grip_left = master[
            [
                "gs006_",
                "gs007_",
            ]
        ].max(axis=1)

        grip_right = master[
            [
                "gs008_",
                "gs009_",
            ]
        ].max(axis=1)

        master["maxgrip"] = pd.concat(
            [
                grip_left,
                grip_right,
            ],
            axis=1
        ).max(axis=1)

        master["grip_asymmetry"] = (
            grip_left - grip_right
        ).abs()

        master = master.drop(
            columns=gs_cols,
            errors="ignore"
        )

    else:
        print(f"[GRIP] WARNING: expected 4 grip columns, found {gs_present}. Skipping.")

    # ============================================================
    # 9a. DERIVE CHAIR-STAND VARIABLES (Wave-5-exclusive bonus, cs.dta)
    # ============================================================
    # cs008_ = time in seconds for five chair stands (lower = better function);
    # 99 = "unable to complete" -- a real, informative worst-case outcome, not a
    # missing-value sentinel, so it is NOT left as a raw numeric 99 (that would
    # read as an implausible outlier) and NOT folded into the generic -1/-2/-3/-9
    # missing-code mask. The single-stand result, cs004_, is used
    # as a fallback flag for respondents who never reached the timed test.

    cs_cols = ["cs002_", "cs004_", "cs008_"]
    cs_present = [c for c in cs_cols if c in master.columns]

    if not cs_present:
        # cs.dta is Wave-5-only and is excluded from pooled (intersection) builds.
        print("[CHAIR-STAND] cs.dta not loaded for this cohort - skipping (expected when pooling).")
    elif len(cs_present) == 3:
        cs008_clean = pd.to_numeric(master["cs008_"], errors="coerce")
        cs008_clean = cs008_clean.mask(cs008_clean.lt(0))
        cs004_clean = pd.to_numeric(master["cs004_"], errors="coerce")
        cs004_clean = cs004_clean.mask(cs004_clean.lt(0))

        master["chair_stand_time"] = cs008_clean.where(
            (cs008_clean >= 0) & (cs008_clean <= 98)
        )

        unable = pd.Series(np.nan, index=master.index, dtype=float)
        attempted = cs004_clean.notna() | cs008_clean.notna()
        unable[attempted] = 0.0
        unable[(cs008_clean == 99) | (cs004_clean == 3)] = 1.0
        master["chair_stand_unable"] = unable

        master = master.drop(columns=cs_cols, errors="ignore")
    else:
        print(f"[CHAIR-STAND] WARNING: expected 3 cs columns, found {cs_present}. Skipping.")

    # ============================================================
    # 9b. NEW DERIVED VARIABLES - HOUSEHOLD, NON-LINEAR AGE, MEMORY DROP
    # ============================================================

    # Living alone - a candidate predictor of subsequent hospitalization
    if "hhsize" in master.columns:
        household_size = pd.to_numeric(master["hhsize"], errors="coerce")
        household_size = household_size.mask(household_size.le(0))
        master["living_alone"] = household_size.eq(1).where(
            household_size.notna(), np.nan
        ).astype(float)

    # Age squared - permits a non-linear relationship with subsequent hospitalization
    if "age" in master.columns:
        master["age_squared"] = pd.to_numeric(master["age"], errors="coerce") ** 2


    # Memory drop - how much recall falls from the immediate to the delayed test.
    # cf008tot is the immediate recall score (words remembered straight away),
    # cf016tot is the delayed recall score (same words a little later).
    # A bigger drop means more forgetting between the two tests.
    if "cf008tot" in master.columns and "cf016tot" in master.columns:
        immediate = pd.to_numeric(master["cf008tot"], errors="coerce")
        delayed = pd.to_numeric(master["cf016tot"], errors="coerce")
        # Treat SHARE missing codes as missing before subtracting
        immediate = immediate.mask(immediate < 0)
        delayed = delayed.mask(delayed < 0)
        master["memory_drop"] = immediate - delayed


    # ============================================================
    # 10. CONFIRM FINANCIAL BURDEN VARIABLES ARE EXCLUDED
    # ============================================================

    financial_burden_cols = [
        "inpat6_f",
        "outpa6_f",
        "drugs6_f",
    ]

    remaining_financial_cols = [
        c for c in financial_burden_cols
        if c in master.columns
    ]

    if remaining_financial_cols:
        raise ValueError(
            f"Financial burden variables should have been excluded but remain: {remaining_financial_cols}"
        )


    included = baseline_age_eligible.merge(master[["mergeid"]].assign(included=1),
                                           on="mergeid", how="left")
    included["included"] = included["included"].fillna(0).astype(int)
    def summarize(flag):
        subset = included[included["included"].eq(flag)]
        age_v = pd.to_numeric(subset["age"], errors="coerce")
        chronic_v = pd.to_numeric(subset["chronic"], errors="coerce")
        prior = pd.to_numeric(subset["hc012_"], errors="coerce")
        female = pd.to_numeric(subset["gender"], errors="coerce")
        return {"n": int(len(subset)), "age_mean": float(age_v.mean()),
                "chronic_mean": float(chronic_v.mask(chronic_v.lt(0)).mean()),
                "female_pct": float(100 * female.eq(2).mean()),
                "baseline_hospitalization_pct": float(100 * prior.eq(1).mean())}
    master.attrs["cohort_flow"] = {
        "prediction_wave": int(pred_wave), "outcome_wave": int(target_wave),
        "all_module_records": int(age_before), "age_eligible": int(age_after),
        "outcome_wave_hc_matched": int(after_future_join),
        "valid_outcome": int(after_future_valid),
        "included": summarize(1), "excluded": summarize(0),
        "outcome_any_event_n": int(master["future_hc012_"].eq(1).sum()),
        "outcome_recurrent_event_n": int(master["future_hc013_"].ge(2).sum()),
    }
    return master
