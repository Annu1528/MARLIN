"""
MARLIN - regenerate the paper figures from the FINAL model (12 numeric features + vessel type).

Put this file in the same folder as  marlin_scored_jan02.csv  and run:
    pip install pandas numpy scikit-learn xgboost shap matplotlib
    python make_figures.py

Creates (300 dpi PNG):
    fig3_error_distribution.png   -> paper Fig. 3
    fig4_shap_importance.png      -> paper Fig. 4  (all 13 features)
    fig5_temporal.png             -> paper Fig. 5
and prints the confusion matrix so you can check it matches the paper (10,193 / 1,432 / 865 ...).
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")
try:
    from xgboost import XGBClassifier
    model = XGBClassifier(objective="multi:softprob", num_class=3, n_estimators=300, max_depth=6,
                          learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          random_state=42, eval_metric="mlogloss", n_jobs=-1)
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.05, random_state=42)
    print("WARNING: xgboost not installed - using a stand-in model. Install xgboost for the real figures.")

INPUT = "marlin_scored_jan02.csv"
NUM = ["mean_sog", "std_sog", "min_sog", "max_sog", "mean_abs_acceleration", "max_abs_acceleration",
       "mean_course_change", "max_course_change", "std_course_change", "mean_turning_rate",
       "max_turning_rate", "loitering_ratio"]
CAT = ["vessel_type"]
LAB = {"Low": 0, "Medium": 1, "High": 2}
NAMES = ["Low", "Medium", "High"]

df = pd.read_csv(INPUT, parse_dates=["prediction_time"])
df = df[df.risk_class.isin(NAMES)].copy()
df["y"] = df.risk_class.map(LAB)
tr, te = df[df.split == "train"], df[df.split == "test"].copy()

pre = ColumnTransformer([
    ("numeric", Pipeline([("imp", SimpleImputer(strategy="median"))]), NUM),
    ("categorical", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])
Xtr = pre.fit_transform(tr[NUM + CAT]); Xte = pre.transform(te[NUM + CAT])
names = pre.get_feature_names_out()
print("Training...")
model.fit(Xtr, tr.y)
pred = model.predict(Xte).astype(int)
yte = te.y.to_numpy()
cm = confusion_matrix(yte, pred)
print(f"\nTest accuracy {accuracy_score(yte, pred):.4f}  macro-F1 {f1_score(yte, pred, average='macro'):.4f}"
      "   (paper: 0.7050 / 0.6762)")
print("Confusion matrix (rows=actual Low/Med/High):\n", cm)

# ------------------------------------------------------------------ Fig 3: error distribution
errs = [(f"{NAMES[i]}\u2192{NAMES[j]}", cm[i, j]) for i in range(3) for j in range(3) if i != j]
errs.sort(key=lambda t: -t[1])
fig, ax = plt.subplots(figsize=(7, 4.2))
bars = ax.bar([e[0] for e in errs], [e[1] for e in errs], color="#1f77b4")
ax.bar_label(bars, fmt="%d", padding=2, fontsize=8)
ax.set_ylabel("Number of samples"); ax.set_xlabel("Actual \u2192 predicted class")
ax.set_title("Distribution of classification errors (test set)")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout(); fig.savefig("fig3_error_distribution.png", dpi=300); plt.close(fig)
print("Saved fig3_error_distribution.png")

# ------------------------------------------------------------------ Fig 5: temporal
t0 = te.prediction_time
edges = [pd.Timestamp("2024-01-02 16:00"), pd.Timestamp("2024-01-02 20:00"), pd.Timestamp("2024-01-03 00:00")]
labels, accs, f1s = [], [], []
for a, b, nm in zip(edges[:-1], edges[1:], ["16:00\u201320:00", "20:00\u201324:00"]):
    k = ((t0 >= a) & (t0 < b)).to_numpy()
    labels.append(f"{nm}\n(n={k.sum():,})")
    accs.append(accuracy_score(yte[k], pred[k])); f1s.append(f1_score(yte[k], pred[k], average="macro"))
    print(f"  {nm}: n={k.sum()}  acc={accs[-1]:.4f}  macro-F1={f1s[-1]:.4f}")
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(len(labels)); w = 0.35
b1 = ax.bar(x - w / 2, accs, w, label="Accuracy"); b2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1")
ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2); ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.0); ax.set_ylabel("Score")
ax.set_xlabel("Test time period"); ax.legend(loc="lower right")
ax.set_title("Performance across test-period intervals")
fig.tight_layout(); fig.savefig("fig5_temporal.png", dpi=300); plt.close(fig)
print("Saved fig5_temporal.png")

# ------------------------------------------------------------------ Fig 4: SHAP (all 13 features)
try:
    import shap
    rng = np.random.default_rng(42)
    idx = rng.choice(len(Xte), size=min(5000, len(Xte)), replace=False)
    sv = shap.TreeExplainer(model).shap_values(Xte[idx])
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv          # -> samples x features x classes
    imp = np.abs(sv).mean(axis=0).sum(axis=1)                           # mean |SHAP|, summed over the 3 classes
    s = pd.Series(imp, index=[n.split("__", 1)[1] for n in names])
    onehot = [i for i in s.index if i.startswith("vessel_type")]
    s = pd.concat([s.drop(onehot), pd.Series({"vessel_type (all categories)": s[onehot].sum()})])
    s = s.sort_values()
    pd.DataFrame({"feature": s.index[::-1], "mean_abs_shap": s.values[::-1]}).to_csv("shap_importance_final.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    bars = ax.barh(s.index, s.values, color="#1f77b4")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlabel("Mean |SHAP value| (summed over classes)"); ax.set_title("Global SHAP feature importance")
    ax.grid(axis="x", linestyle="--", alpha=0.3); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("fig4_shap_importance.png", dpi=300); plt.close(fig)
    print("Saved fig4_shap_importance.png  (", len(s), "bars )")
    print(s.sort_values(ascending=False).round(3).to_string())
except ImportError:
    print("shap is not installed -> run:  pip install shap   and run this script again for Fig. 4")
print("\nDone.")