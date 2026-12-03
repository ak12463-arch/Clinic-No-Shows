"""
Clinic no-shows: should the clinic overbook this slot?

Reproduces every number on the slides.
Run:  python analysis.py
Needs: pandas, numpy, scikit-learn, matplotlib
Outputs: results/ (summary.json, tree.png, tree_rules.txt)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
HERE = Path(__file__).parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

# Value per appointment (from the cost table)
VALUE = {"TN": 0, "FP": -60, "FN": -120, "TP": 0}
# Assumed yearly volume: 40 appointments/day x 250 clinic days
YEARLY_APPTS = 40 * 250

# ---------------------------------------------------------------- data + split
df = pd.read_csv(HERE / "data" / "clinic_appointments.csv")
df["y"] = (df["no_show"] == "no-show").astype(int)          # 1 = no-show
print(f"Rows: {len(df)}  no-shows: {df.y.sum()} ({df.y.mean():.1%})")

train, test = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=SEED)
print(f"Train: {len(train)} ({train.y.mean():.1%} no-show)  "
      f"Test: {len(test)} ({test.y.mean():.1%} no-show)")

# appointment_hour is left out: no-shows and check-ins have the same average hour
FEATS = ["prior_no_shows", "sms_reminder", "lead_time_days",
         "new_patient", "distance_miles", "age"]
DEPTH = 3

# ---------------------------------------------------------------- fit v1
v1 = DecisionTreeClassifier(max_depth=DEPTH, min_samples_leaf=5, random_state=SEED)
v1.fit(train[FEATS], train["y"])
rules = export_text(v1, feature_names=FEATS)
print("\n" + rules)
(OUT / "tree_rules.txt").write_text(rules)

t = v1.tree_
root = FEATS[t.feature[0]]
level2 = [FEATS[t.feature[c]] for c in (t.children_left[0], t.children_right[0])
          if t.feature[c] >= 0]
used = sorted({FEATS[f] for f in t.feature if f >= 0}, key=FEATS.index)
print(f"Root split: {root}; second level: {level2}; all used: {used}")


# ---------------------------------------------------------------- evaluate
def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "accuracy": float((tn + tp) / len(y)),
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0}


y_te = test["y"].to_numpy()
base = metrics(y_te, np.zeros_like(y_te))
model = metrics(y_te, v1.predict(test[FEATS]))
train_acc = float(v1.score(train[FEATS], train["y"]))
print(f"\nBaseline test: {base}")
print(f"v1 test:       {model}")
print(f"v1 accuracy  train {train_acc:.3f}  test {model['accuracy']:.3f}")


# ---------------------------------------------------------------- decision rule
def decide(appt):
    """Overbook if v1 predicts a no-show, hold otherwise."""
    x = pd.DataFrame([appt])[FEATS]
    return "overbook" if v1.predict(x)[0] == 1 else "hold"


def leaf_path(appt):
    """Readable path of splits an appointment follows down the tree."""
    x = pd.DataFrame([appt])[FEATS]
    node, steps = 0, []
    while t.children_left[node] != -1:
        f, thr = FEATS[t.feature[node]], t.threshold[node]
        v = x.iloc[0][f]
        if v <= thr:
            steps.append(f"{f} <= {thr:g}"); node = t.children_left[node]
        else:
            steps.append(f"{f} > {thr:g}"); node = t.children_right[node]
    counts = t.value[node][0] * t.n_node_samples[node]   # fractions -> counts
    n = int(t.n_node_samples[node])
    rate = float(counts[1] / counts.sum())
    return {"leaf_id": int(node), "path": steps, "n_train": n, "no_show_rate": rate}


upcoming = {
    "D": dict(lead_time_days=21, prior_no_shows=1, age=27, distance_miles=9.5,
              sms_reminder=0, new_patient=1, appointment_hour=15),
    "E": dict(lead_time_days=3, prior_no_shows=0, age=61, distance_miles=2.0,
              sms_reminder=1, new_patient=0, appointment_hour=9),
}
decisions = {}
for k, a in upcoming.items():
    decisions[k] = {"decision": decide(a), **leaf_path(a)}
    print(f"{k}: {decisions[k]}")


# ---------------------------------------------------------------- value
def value(m):
    total = sum(m[c] * VALUE[c] for c in VALUE)
    per = total / (m["TN"] + m["FP"] + m["FN"] + m["TP"])
    return {"total": total, "per_appt": per, "per_year": per * YEARLY_APPTS}


val = {"baseline": value(base), "v1": value(model)}
print(f"\nValue on {len(test)} test appointments: {val}")
print(f"Yearly volume assumed: {YEARLY_APPTS:,}")

# ---------------------------------------------------------------- tree picture
fig, ax = plt.subplots(figsize=(13, 6), dpi=200)
plot_tree(v1, feature_names=FEATS, class_names=["show", "no-show"], filled=False,
          impurity=False, proportion=False, rounded=True, fontsize=11, ax=ax)
fig.tight_layout()
fig.savefig(OUT / "tree.png")

summary = {
    "seed": SEED, "n_total": len(df), "n_noshow": int(df.y.sum()),
    "n_train": len(train), "n_test": len(test),
    "train_noshow_rate": float(train.y.mean()), "test_noshow_rate": float(test.y.mean()),
    "features": FEATS, "dropped": ["appointment_hour"], "depth": DEPTH,
    "root": root, "level2": level2, "used": used,
    "test": {"baseline": base, "v1": model}, "v1_train_accuracy": train_acc,
    "decisions": decisions, "value": val, "yearly_appts": YEARLY_APPTS,
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nSaved results to {OUT}/")
