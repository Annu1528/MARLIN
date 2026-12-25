"""
MARLIN revision experiments (addresses Reviewer 3 + Reviewer 7).

Run from the folder that contains  marlin_model_base_jan02.csv
(the output of build_marlin_dataset.py, i.e. features + future behaviour, BEFORE scoring).

    python marlin_revision_experiments.py

Optional second day / region for a true out-of-time-and-place test:
    python marlin_revision_experiments.py --extra marlin_model_base_OTHERDAY.csv

Everything is re-fitted from scratch on the training split only
(percentile CDFs, label thresholds, imputers), so there is no label leakage
from validation/test into the label definition.

Outputs -> ./revision_outputs/*.csv  (copy the numbers into the paper)
"""
import argparse, itertools, os, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
try:
    from xgboost import XGBClassifier
    def make_xgb():
        return XGBClassifier(objective="multi:softprob", num_class=3, n_estimators=300,
                             max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, random_state=42,
                             eval_metric="mlogloss", n_jobs=-1)
    XGB_NAME = "XGBoost"
except ImportError:                      # fallback only so the script still runs
    from sklearn.ensemble import HistGradientBoostingClassifier
    def make_xgb():
        return HistGradientBoostingClassifier(max_iter=300, max_depth=6,
                                              learning_rate=0.05, random_state=42)
    XGB_NAME = "GradBoost(fallback - install xgboost!)"

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="marlin_model_base_jan02.csv")
ap.add_argument("--extra", default=None, help="base CSV of another day/region (test only)")
ap.add_argument("--gap", type=int, default=60, help="embargo in minutes (>= 60 for 30+30 windows)")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
os.makedirs("revision_outputs", exist_ok=True)

NUM = ["mean_sog", "std_sog", "min_sog", "max_sog", "mean_abs_acceleration",
       "max_abs_acceleration", "mean_course_change", "max_course_change",
       "std_course_change", "mean_turning_rate", "max_turning_rate", "loitering_ratio"]
CAT = ["vessel_type"]
FUT = ["future_std_sog", "future_mean_abs_acceleration", "future_mean_course_change"]
HIS = ["std_sog", "mean_abs_acceleration", "mean_course_change"]   # same 3 quantities, past window
NAMES = ["Low", "Medium", "High"]


# ---------------------------------------------------------------- helpers
def ecdf(v, ref):
    ref = np.sort(ref[~np.isnan(ref)])
    out = np.full(len(v), np.nan)
    k = ~np.isnan(v)
    out[k] = np.searchsorted(ref, v[k], side="right") / len(ref)
    return out


def composite(df, cols, ref_df, ref_cols):
    P = np.column_stack([ecdf(df[c].to_numpy(float), ref_df[r].to_numpy(float))
                         for c, r in zip(cols, ref_cols)])
    s = np.nanmean(P, axis=1)
    s[(~np.isnan(P)).sum(1) < 2] = np.nan          # need >= 2 valid components
    return s


def to_class(s, lo, hi):
    c = np.full(len(s), -1)
    c[s < lo] = 0
    c[(s >= lo) & (s < hi)] = 1
    c[s >= hi] = 2
    return c


def label_and_persistence(d, train_mask):
    """Labels + persistence prediction, everything fitted on the training rows only."""
    tr = d[train_mask]
    s = composite(d, FUT, tr, FUT)
    lo, hi = np.nanquantile(s[train_mask.to_numpy()], [0.60, 0.85])
    d = d.copy()
    d["y"] = to_class(s, lo, hi)
    # persistence: apply the SAME score + thresholds to the historical window
    d["persist"] = to_class(composite(d, HIS, tr, FUT), lo, hi)
    d.attrs["thresholds"] = (lo, hi)
    return d[d.y >= 0]


def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), balanced_acc=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, average="macro"))


def pipe(clf, scale=False):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    cat = [("imp", SimpleImputer(strategy="most_frequent")),
           ("oh", OneHotEncoder(handle_unknown="ignore"))]
    return Pipeline([("pre", ColumnTransformer([("n", Pipeline(num), NUM),
                                                ("c", Pipeline(cat), CAT)])), ("clf", clf)])


def vessel_boot(y, preds, vessels, B, seed=0):
    """Vessel-clustered bootstrap of macro-F1 for several prediction vectors (paired)."""
    uv, inv = np.unique(vessels, return_inverse=True)
    cms = {}
    for k, p in preds.items():
        M = np.zeros((len(uv), 3, 3))
        np.add.at(M, (inv, y, p), 1)
        cms[k] = M

    def f1(M):
        tp = np.diag(M); fp = M.sum(0) - tp; fn = M.sum(1) - tp
        return (2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)).mean()

    rng = np.random.default_rng(seed)
    out = {k: [] for k in cms}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uv), len(uv)), minlength=len(uv))
        for k, M in cms.items():
            out[k].append(f1(np.tensordot(w, M, 1)))
    return {k: np.array(v) for k, v in out.items()}


# ---------------------------------------------------------------- data
raw = pd.read_csv(args.base, parse_dates=["prediction_time"]).sort_values("prediction_time").reset_index(drop=True)
n = len(raw); a, b = int(n * .6), int(n * .8)
raw["split"] = "test"
raw.loc[:a - 1, "split"] = "train"
raw.loc[a:b - 1, "split"] = "validation"
t_val0, t_te0 = raw.loc[a, "prediction_time"], raw.loc[b, "prediction_time"]


def make_split(gap_min):
    d = raw.copy()
    if gap_min > 0:
        g = pd.Timedelta(minutes=gap_min)
        # info windows are [t-30, t+30]; samples closer than 60 min share raw observations
        d = d[~(((d.split == "train") & (d.prediction_time > t_val0 - g)) |
                ((d.split == "validation") & (d.prediction_time > t_te0 - g)))]
    d = d.reset_index(drop=True)
    return label_and_persistence(d, d.split == "train")


# ---------------------------------------------------------------- experiments
summary, boot_rows = [], []
for gap in (0, args.gap):
    d = make_split(gap)
    tr, va, te = (d[d.split == s] for s in ("train", "validation", "test"))
    models = {XGB_NAME: pipe(make_xgb()),
              "RandomForest": pipe(RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                                          class_weight="balanced", n_jobs=-1, random_state=42)),
              "LogisticRegression": pipe(LogisticRegression(class_weight="balanced", solver="saga",
                                                            max_iter=300), scale=True)}
    preds = {}
    for name, m in models.items():
        m.fit(tr[NUM + CAT], tr.y)
        preds[name] = m.predict(te[NUM + CAT]).astype(int)
    preds["Persistence"] = te.persist.to_numpy().astype(int)
    tag = "original_split" if gap == 0 else f"purged_{gap}min"
    for k, p in preds.items():
        summary.append(dict(setting=tag, model=k, n_train=len(tr), n_test=len(te), **metrics(te.y, p)))
    print(f"\n[{tag}] thresholds {d.attrs['thresholds']}  train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    print(pd.DataFrame([r for r in summary if r["setting"] == tag]).round(4).to_string(index=False))

    if gap == args.gap:                                   # keep the purged run for the rest
        keep = dict(d=d, tr=tr, va=va, te=te, models=models, preds=preds)
        bt = vessel_boot(te.y.to_numpy(), preds, te.mmsi.to_numpy(), args.boot)
        for k, v in bt.items():
            boot_rows.append(dict(comparison=k, mean=v.mean(), ci_low=np.percentile(v, 2.5), ci_high=np.percentile(v, 97.5)))
        for other in ("RandomForest", "Persistence", "LogisticRegression"):
            dlt = bt[XGB_NAME] - bt[other]
            boot_rows.append(dict(comparison=f"{XGB_NAME} minus {other}", mean=dlt.mean(),
                                  ci_low=np.percentile(dlt, 2.5), ci_high=np.percentile(dlt, 97.5)))

pd.DataFrame(summary).to_csv("revision_outputs/model_comparison_purged_vs_original.csv", index=False)
pd.DataFrame(boot_rows).to_csv("revision_outputs/bootstrap_macro_f1_vessel_clustered.csv", index=False)
print("\nVessel-clustered bootstrap macro-F1 (purged split):")
print(pd.DataFrame(boot_rows).round(4).to_string(index=False))

d, tr, va, te = keep["d"], keep["tr"], keep["va"], keep["te"]
xgb = keep["models"][XGB_NAME]
yte = te.y.to_numpy()

# ---- unseen vessels (vessels absent from the training split), with CI
unseen = te[~te.mmsi.isin(tr.mmsi)]
pu = xgb.predict(unseen[NUM + CAT]).astype(int)
bu = vessel_boot(unseen.y.to_numpy(), {"u": pu}, unseen.mmsi.to_numpy(), args.boot)["u"]
row = dict(n_samples=len(unseen), n_vessels=unseen.mmsi.nunique(),
           class_counts=np.bincount(unseen.y, minlength=3).tolist(), **metrics(unseen.y, pu),
           macro_f1_ci_low=np.percentile(bu, 2.5), macro_f1_ci_high=np.percentile(bu, 97.5))
pd.DataFrame([row]).to_csv("revision_outputs/unseen_vessels.csv", index=False)
print("\nUnseen vessels:", row)

# ---- per vessel type
P = xgb.predict_proba(te[NUM + CAT]); px = P.argmax(1)
rows = []
for vt, g in te.assign(pred=px).groupby("vessel_type"):
    rows.append(dict(vessel_type=vt, n=len(g), vessels=g.mmsi.nunique(),
                     pct_medium_high=(g.y > 0).mean(), error_rate=(g.pred != g.y).mean(),
                     macro_f1=f1_score(g.y, g.pred, average="macro")))
pd.DataFrame(rows).sort_values("n", ascending=False).to_csv("revision_outputs/per_vessel_type.csv", index=False)

# ---- calibration with bin counts + ECE + Brier
conf = P.max(1); ok = (px == yte)
edges = [0, .5, .6, .7, .8, .9, 1.0001]; ece = 0; cal = []
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (conf >= lo) & (conf < hi)
    if k.any():
        gap_ = abs(conf[k].mean() - ok[k].mean()); ece += gap_ * k.mean()
        cal.append(dict(bin=f"{lo:.1f}-{min(hi, 1):.1f}", samples=int(k.sum()),
                        mean_conf=conf[k].mean(), accuracy=ok[k].mean(), gap=gap_))
pd.DataFrame(cal).to_csv("revision_outputs/calibration_bins.csv", index=False)
brier = ((P - np.eye(3)[yte]) ** 2).sum(1).mean()
print(f"\nECE={ece:.4f}  Brier={brier:.4f}")

# ---- class-separation: probability re-weighting tuned on VALIDATION only
Pv = xgb.predict_proba(va[NUM + CAT])
best = max(((f1_score(va.y, (Pv * [1, w1, w2]).argmax(1), average="macro"), (1, w1, w2))
            for w1, w2 in itertools.product(np.arange(.6, 2.01, .1), repeat=2)))
before, after = metrics(yte, px), metrics(yte, (P * best[1]).argmax(1))
pd.DataFrame([dict(stage="before", **before), dict(stage=f"after w={np.round(best[1], 2).tolist()}", **after)]
             ).to_csv("revision_outputs/class_weight_tuning.csv", index=False)
print("Val-tuned weights", np.round(best[1], 2), "\n before", before, "\n after ", after)

# ---- where does the model beat persistence? (state-change analysis)
chg = (te.persist.to_numpy() != yte)
print(f"\nPersistence wrong on {chg.mean():.1%} of test samples. "
      f"Model acc where persistence right: {(px[~chg] == yte[~chg]).mean():.3f}; "
      f"where persistence wrong (state change): {(px[chg] == yte[chg]).mean():.3f}")

# ---- optional: other day / region, trained on Jan-02 train+val, scored with Jan-02 train thresholds
if args.extra:
    ex = pd.read_csv(args.extra, parse_dates=["prediction_time"])
    trv = d[d.split.isin(["train"])]
    s = composite(ex, FUT, trv, FUT); lo, hi = d.attrs["thresholds"]
    ex["y"] = to_class(s, lo, hi); ex = ex[ex.y >= 0]
    ex["persist"] = to_class(composite(ex, HIS, trv, FUT), lo, hi)
    pe = xgb.predict(ex[NUM + CAT]).astype(int)
    res = [dict(model=XGB_NAME, **metrics(ex.y, pe)), dict(model="Persistence", **metrics(ex.y, ex.persist))]
    pd.DataFrame(res).to_csv("revision_outputs/extra_day_or_region.csv", index=False)
    print("\nEXTRA DAY/REGION:\n", pd.DataFrame(res).round(4).to_string(index=False))
print("\nDone. CSVs are in ./revision_outputs/")
