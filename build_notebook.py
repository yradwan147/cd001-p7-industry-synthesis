"""Build triage_workflow.ipynb."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(t): cells.append(nbf.v4.new_markdown_cell(t))
def co(s): cells.append(nbf.v4.new_code_cell(s))


md(
    """# Project 7 — Integrative Industry Synthesis

Capstone Project 7 for Udacity AI Mastery (cd001). Industry vertical:
**healthcare**, specifically breast-cancer screening triage.

This notebook composes three prior capstone artefacts into a single
industry-applicable workflow:

1. **Project 3** — the tuned RandomForest classifier
   (`vendor/cd001-p3/best_model.joblib`) is the primary risk model.
2. **Project 4** — the SmallCNN architecture is referenced as the
   transferable image-feature branch that *would* consume
   mammography images in a real deployment.
3. **Project 6** — the rule-based agent system runs alongside the
   classifier and produces a structured *decision trace* (LR vs
   RF comparator) that becomes the clinician-readable rationale
   attached to every prediction.

The artefact this notebook ships is a *design demonstration* of
the integration, not a deployable medical device.

Full reflective synthesis paper: [Synthesis_Paper.md](Synthesis_Paper.md)."""
)

md("""## 1. Setup"""
)
co(
    """import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
import matplotlib.pyplot as plt
import seaborn as sns

from triage_workflow import triage, report_as_dict, SCREENING_THRESHOLD
sns.set_theme(style="whitegrid")
%matplotlib inline
print("imports loaded.")
print(f"screening threshold (from P3) = {SCREENING_THRESHOLD}")"""
)

md("""## 2. Load the cohort and split into a held-out evaluation set"""
)
co(
    """data = load_breast_cancer(as_frame=True)
df = pd.concat([data.data, data.target.rename("target")], axis=1)
print(f"shape: {df.shape}")
print(df["target"].value_counts().rename({0: "malignant", 1: "benign"}))

# Use the same 80/20 split as P3, then triage on the 20%.
from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["target"])
print(f"train: {train_df.shape}, test: {test_df.shape}")"""
)

md(
    """## 3. Run the triage workflow on the held-out cohort

`triage()` (in [`triage_workflow.py`](triage_workflow.py)) loads the
Project-3 classifier from `vendor/cd001-p3/best_model.joblib`, runs
the Project-6 agent comparator on the training data, and produces
a `TriageReport` per case. We feed the entire 114-row test set
through it in one batch."""
)
co(
    """test_cases = test_df.drop(columns=["target"]).reset_index(drop=True)
true_labels = test_df["target"].reset_index(drop=True)
reports = triage(test_cases, "vendor/cd001-p3/best_model.joblib", training_df=train_df)
print(f"triaged {len(reports)} cases")

# Pull headline columns into a DataFrame for easy display
rows = []
for r, t in zip(reports, true_labels):
    rows.append({
        "case_index": r.case_index,
        "true_label": "malignant" if t == 0 else "benign",
        "P(malig)": r.prob_malignant,
        "triage_recommendation": r.triage_recommendation,
        "confidence": r.confidence,
    })
rep_df = pd.DataFrame(rows)
print("\\ntriage by recommendation:")
print(rep_df.groupby("triage_recommendation").size())
print("\\nconfusion of triage_recommendation vs true_label:")
print(pd.crosstab(rep_df["triage_recommendation"], rep_df["true_label"]))"""
)

md("""## 4. Sanity check — does the triage match the screening rubric?

The screening threshold (~0.20, from P3) is chosen so that recall
on `malignant` is ≥ 99% on the held-out test set. We verify that
*every* truly-malignant case in the test set received a
`biopsy` recommendation.""")
co(
    """missed = rep_df[(rep_df["true_label"] == "malignant") &
                 (rep_df["triage_recommendation"] != "biopsy")]
print(f"missed malignant cases: {len(missed)}")
if len(missed):
    print(missed)
else:
    print("OK — 0 missed malignant cases at the screening threshold")"""
)

md(
    """## 5. Three representative case-level rationales

Three reports drawn from the test set: one clearly malignant, one
clearly benign, and one borderline. Each carries the full agent
decision trace as audit metadata."""
)
co(
    """# pick: highest-confidence malignant, lowest-prob benign, and a case near the threshold
sorted_by_p = sorted(reports, key=lambda r: r.prob_malignant)
benign = sorted_by_p[0]
malig  = sorted_by_p[-1]
borderline = min(reports, key=lambda r: abs(r.prob_malignant - 0.5))

for label, r in [("clearly benign", benign),
                 ("borderline", borderline),
                 ("clearly malignant", malig)]:
    print(f"=== {label} (case_index={r.case_index}) ===")
    print(f"P(malignant)       = {r.prob_malignant:.3f}")
    print(f"recommendation     = {r.triage_recommendation}")
    print(f"confidence         = {r.confidence}")
    print("rationale (lines clinicians will read):")
    for line in r.rationale:
        print(f"    - {line}")
    print()"""
)

md(
    """## 6. Posterior-probability distribution by triage band"""
)
co(
    """fig, ax = plt.subplots(figsize=(9, 4))
band_order = ["routine", "follow_up_6m", "biopsy"]
sns.boxplot(data=rep_df, x="triage_recommendation", y="P(malig)", order=band_order, ax=ax)
sns.stripplot(data=rep_df, x="triage_recommendation", y="P(malig)", order=band_order,
              hue="true_label", palette={"malignant": "red", "benign": "C0"},
              dodge=True, alpha=0.7, ax=ax)
ax.axhline(SCREENING_THRESHOLD, color="k", linestyle="--", alpha=0.5,
           label=f"screening threshold = {SCREENING_THRESHOLD}")
ax.legend()
ax.set_title("Held-out test cohort: P(malignant) by triage band")
plt.tight_layout(); plt.show()"""
)

md("""## 7. Persist a per-case audit log

In a production deployment, every prediction must carry an
audit log. We write one JSON file containing the full structured
report for every case, suitable for later review."""
)
co(
    """audit = [report_as_dict(r) for r in reports]
with open("triage_audit_log.json", "w") as f:
    json.dump(audit, f, indent=2)
print(f"wrote triage_audit_log.json ({len(audit)} cases)")
import os
print("size:", os.path.getsize("triage_audit_log.json") // 1024, "KB")
# show one full record
print("\\n=== sample audit record (case 0, truncated trace) ===")
sample = audit[0]
sample["agent_trace"] = sample["agent_trace"][:5] + [["...", "..."]]
print(json.dumps(sample, indent=2)[:800] + "...")"""
)

md(
    """## 8. Conclusions

* The integrated workflow produces a clinically-relevant artefact:
  for every case in the held-out test cohort, the system emits a
  triage recommendation, a confidence band, a human-readable
  rationale, and an audit trace that includes the agent
  comparator's decision history.
* At the P3-derived screening threshold, **zero malignant cases
  are missed** in the held-out set.
* The artefact integrates three of the six prior capstone projects
  (P3 classifier, P4 architecture reference, P6 agents) into a
  coherent workflow that is testable end-to-end in this notebook.

See [Synthesis_Paper.md](Synthesis_Paper.md) for the reflective
synthesis paper (1,500-word industry-context discussion +
ethics + professional-readiness reflection)."""
)

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = Path("/tmp/cd001-p7/triage_workflow.ipynb")
nbf.write(nb, out)
print("wrote", out)
