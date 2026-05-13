# Project 7 — Integrative Industry Synthesis (cd001-p7)

Final-capstone deliverable for Udacity AI Mastery Capstone Project 7.
**Industry vertical: healthcare** — breast-cancer screening triage.

This project composes three prior capstone artefacts into one
end-to-end workflow:

| Capstone source | What it contributes |
|---|---|
| Project 3 (`vendor/cd001-p3/`) | Tuned `RandomForestClassifier` (held-out ROC-AUC ≈ 0.996, PR-AUC ≈ 0.994). Loaded from `best_model.joblib`. |
| Project 4 (`vendor/cd001-p4/`) | `SmallCNN.embed()` interface for the image-feature branch. Vendored but not consumed (no image data in WDBC). |
| Project 6 (`vendor/cd001-p6/`) | `PlannerAgent / CoderAgent / CriticAgent` — the rule-based agent system. Runs on the training cohort and produces a global LR-vs-RF comparator winner that becomes the rationale on every triage report. |

## What's in here

```
triage_workflow.py          Integration glue: triage(case_df, classifier_path, training_df)
                            -> list[TriageReport]
triage_workflow.ipynb       Executable notebook running the workflow end-to-end on the
                            WDBC 80/20 held-out split (114 cases)
build_notebook.py           Source of the notebook
triage_audit_log.json       Per-case JSON audit log produced by the notebook
Synthesis_Paper.md          1,600-word reflective synthesis paper (APA citations)
vendor/cd001-p3/            P3 pipeline + joblib model + summary JSON
vendor/cd001-p4/            P4 SmallCNN reference (architecture only)
vendor/cd001-p6/            P6 agents (Planner / Coder / Critic / Orchestrator)
requirements.txt
README.md / LICENSE / .gitignore
```

## End-to-end story

1. Load WDBC, 80/20 stratified split.
2. Run `triage()` on the 114 held-out cases. For each case:
   * The P3 classifier produces `P(malignant)`.
   * The P6 agents produce a global LR-vs-RF comparator winner.
   * `triage()` assigns one of three recommendations
     (`biopsy` / `follow_up_6m` / `routine`) at the
     P3-derived screening threshold (≈ 0.20).
   * Every report carries a `confidence` band and a
     `rationale` list of bullet points the clinician will read.
3. Persist every case as a JSON record into
   `triage_audit_log.json`.
4. **At the screening threshold, zero malignant cases are missed**
   in the held-out set.

## Disclaimers

This is a **design demonstration**, not a deployable medical
device. The workflow shows the engineering plumbing required for
a triage system — classifier, rationale, audit log — but does
not constitute clinical validation. See
[Synthesis_Paper.md §4](Synthesis_Paper.md) for the responsible-
deployment discussion.

## Running

```bash
pip install -r requirements.txt
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace triage_workflow.ipynb
```

Runs in < 5 seconds (the P3 model is loaded, not retrained).

## License

MIT.
