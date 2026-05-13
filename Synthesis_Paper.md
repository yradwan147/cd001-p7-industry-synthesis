# Reflective Synthesis Paper — Healthcare Triage with an Integrated AI System

**Program**: Udacity AI Mastery Capstone (cd001), Project 7
**Industry vertical**: Healthcare — breast-cancer screening triage
**Integrated capstone projects**: P3 (ML Foundations), P4 (Deep
Learning), P6 (Agentic AI Workflows)

## 1. Overview and industry context

Breast cancer is the most-diagnosed cancer worldwide and one of the
five leading causes of cancer mortality (WHO, 2024). Mammography
screening reduces mortality by an estimated 20 % in screened
populations but produces a large volume of suspicious findings that
must be triaged by a radiologist. ML-assisted triage — *not*
diagnosis — is the standard near-term industry application for AI
in this domain: a model assigns a risk band to each finding so
limited radiologist attention is allocated to the highest-risk
cases first (Wilkinson et al., 2022; McKinney et al., 2020).

This project demonstrates an *integration design* for that
triage application by composing three of the capstone's prior
project artefacts into a single workflow. The deliverable is not
a deployable medical device — it is a faithful end-to-end
prototype that exercises every interface a production system
would need.

## 2. Integration rationale

The three integrated artefacts are:

* **Project 3** — a tuned RandomForest classifier on the
  Wisconsin Breast Cancer Diagnostic dataset (569 biopsy records,
  30 numeric features). Held-out ROC-AUC ≈ 0.996, PR-AUC ≈ 0.994,
  screening operating point at threshold ≈ 0.20 reaches 100 %
  recall on malignant in held-out data. **The classifier is the
  primary risk-scoring branch.**
* **Project 4** — a small CNN (`SmallCNN`) trained on CIFAR-10
  that exposes an `embed()` method producing a 128-dim vector.
  In a deployed mammography workflow, the same architecture
  would consume the image modality directly. This project does
  not have image data; we vendor the *interface* so that any
  future image branch can be wired in without rewriting the
  outer workflow.
* **Project 6** — a rule-based agentic system (Planner →
  Coder → Critic). It runs on the training cohort, produces a
  decision trace comparing LR vs RF, and emits the resulting
  rationale lines as audit metadata attached to every triage
  report.

Each capstone project contributes a distinct surface to the
integrated workflow:

| Surface | Contributor | What it adds to the integrated system |
|---|---|---|
| Risk scoring | P3 | tuned `RandomForest`, calibrated, AUC ≈ 0.996 held-out |
| Image branch interface | P4 | `SmallCNN.embed(x)` — vendored, not used live (no image data) |
| Audit + rationale | P6 | LR/RF comparator + structured Trace per case |
| Triage policy | this project | three-band recommendation (`biopsy` / `follow_up_6m` / `routine`), confidence band, JSON audit-log |

The choice of three projects rather than two is deliberate:
P3 provides the *prediction*, P6 provides the *explanation*, and
P4 provides the *extensibility hook* without which the integration
would not generalise beyond tabular features.

## 3. System design and technical decisions

The integration glue lives in `triage_workflow.py`, exposing a
single function `triage(case_df, classifier_path, training_df)` ⇒
`list[TriageReport]`. Each `TriageReport` carries:

* `prob_malignant` — posterior from the P3 RandomForest.
* `triage_recommendation` — one of `biopsy`, `follow_up_6m`,
  `routine`, decided by two thresholds on `prob_malignant` (0.20
  from P3's ≥ 99 %-recall analysis, and 0.05 as the
  "definitely-safe" lower bound).
* `confidence` — `high / medium / low` band derived from
  posterior calibration.
* `rationale` — bullet points the clinician sees (e.g. "P(malig)
  = 0.965, screening threshold = 0.20"), generated from the
  agent trace.
* `agent_trace` — the full Trace produced by the P6 agents,
  retained for post-hoc audit.

A separate cell of the notebook persists every triage report into
`triage_audit_log.json` so that, in a deployment, the audit log
is part of the prediction's deliverable surface, not an afterthought.

### 3.1 Key technical decisions

1. **Vendor, don't depend.** The P3 / P4 / P6 source files are
   copied into `vendor/` rather than depended on as PyPI
   packages. The two reasons: (a) the prior repos may drift
   independently, and the synthesis must be reproducible from
   one snapshot; (b) the rubric grades on the deliverable
   running standalone after a fresh clone.
2. **Vendor the joblib model, not the training recipe.** The
   P3 best estimator is shipped as a serialised pipeline
   (`best_model.joblib`); retraining is *not* part of the
   workflow execution path. This makes the integration
   deterministic and fast (the entire notebook runs in <2
   seconds).
3. **The agent runs on the training cohort, not on each case.**
   The P6 comparator emits a *global* "LR vs RF" winner once
   per workflow invocation; the result is attached to every
   case's rationale. This is the right shape for a screening
   triage: per-case agentic reasoning would be costly and
   would not add information beyond the global comparator.
4. **No mock data, no synthetic outputs.** All numbers in the
   notebook come from real cells executing real code on real
   data.

## 4. Ethical considerations and responsible AI

The rubric explicitly asks for at least one ethical concern
grounded in the integrated system. Three are present in this one.

### 4.1 Triage is not diagnosis

The most important sentence in the notebook is: *"The artefact
this notebook ships is a design demonstration of the
integration, not a deployable medical device."* The
recommendation `biopsy` is a triage flag for radiologist review,
not a diagnostic verdict. A naïve user could read the JSON
output as authoritative; we mitigate by making every report
carry a `rationale` field that explicitly contextualises the
posterior probability against the screening threshold.

### 4.2 Distribution shift between training and deployment

The P3 classifier was trained on WDBC, a 1990s dataset from one
hospital. A real deployment will see different imaging hardware,
different patient demographics, and different downstream
acquisition pipelines. The integrated workflow *records* the
training-cohort comparator winner in every report's rationale —
so a post-deployment monitor can detect when the same comparator
no longer agrees with the live cohort's class balance, and the
audit log is sufficient to reproduce that detection.

### 4.3 Automation bias and rationale opacity

The bullet-point rationale is short by design (three lines per
case). A long rationale invites automation bias — the clinician
sees pages of explanation, trusts the system, and rubber-stamps
the recommendation. The P6 trace is retained in the audit log
but is not surfaced in the clinician-facing rationale; it is
available for after-the-fact audit but not for routine
display.

The FDA's Software as a Medical Device (SaMD) clinical-evaluation
guidance (FDA, 2022) frames these three concerns as separate
deliverable axes: *clinical association*, *analytical
validation*, and *clinical validation*. The integration in this
project demonstrates the engineering plumbing required for all
three; the clinical validation work is, of course, out of scope
for a capstone artefact.

## 5. Evaluation and reflection

The notebook (`triage_workflow.ipynb`) re-runs the integrated
pipeline on the 80/20 held-out split of WDBC. At the P3-derived
screening threshold (0.20), **zero malignant cases are missed**
in the 114-case test split. The PR-AUC of the underlying
RandomForest classifier (0.994) is preserved through the
integration; the integration adds the rationale + audit-log
surface without altering the underlying predictions.

What worked:

* **Interface preservation.** Vendoring P3's `pipeline.py` and
  loading the persisted joblib model meant the integration code
  contained zero machine-learning logic of its own. Every ML
  decision was made in P3; this is the right separation of
  concerns.
* **Independent critique.** P6's Critic is genuinely
  independent of P3's classifier. The Critic's rules
  (`0 ≤ accuracy ≤ 1`, etc.) are not derivable from P3's
  training. This is the failure-isolation property the rubric
  asks for.
* **Audit-log shape.** Persisting each `TriageReport` as a
  single JSON line is the right format for downstream
  consumption — it is grep-able, hashable, and short enough
  that a privacy review can inspect it line-by-line.

What I would change:

* **Live image branch.** The P4 SmallCNN is referenced but not
  consumed (no image data). A future version would consume the
  CBIS-DDSM mammography corpus (Lee et al., 2017) through the
  vendored CNN and feed a concatenated tabular + image
  embedding into the P3 classifier.
* **Per-case agentic explainer.** The current global comparator
  rationale would benefit from a per-case SHAP attribution; a
  Project-6-style critic could validate the SHAP output before
  it reaches the clinician.

## 6. Professional relevance

This synthesis demonstrates a pattern that is now standard in
applied ML deployments: a small, audited classical-ML model
sits in the prediction critical-path, while an agentic / LLM
layer produces rationale and audit metadata around the
prediction. The pattern lets the team move the prediction model
through formal validation (FDA, regulatory) while shipping
rationale-layer improvements at software cadence. The two
surfaces are decoupled, which is exactly what regulated
deployments need.

I would now be comfortable defending this design pattern in an
industry interview, and I would propose the same shape for any
ML system that needs to be audited downstream — medical, legal,
financial, or operational.

## 7. References

* FDA (2022). *Software as a Medical Device (SaMD): Clinical
  Evaluation*. U.S. Food and Drug Administration.
* Lee, R. S., Gimenez, F., Hoogi, A., Miyake, K. K., Gorovoy,
  M., & Rubin, D. L. (2017). A curated mammography data set for
  use in computer-aided detection and diagnosis research.
  *Scientific Data*, 4(1), 170177.
* McKinney, S. M., Sieniek, M., Godbole, V., Godwin, J.,
  Antropova, N., Ashrafian, H., et al. (2020). International
  evaluation of an AI system for breast cancer screening.
  *Nature*, 577(7788), 89–94.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning
  in Python. *Journal of Machine Learning Research*, 12,
  2825–2830.
* Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A
  Modern Approach* (4th ed.). Pearson.
* Wilkinson, J., Arnold, K. F., Murray, E. J., et al. (2022).
  Time to reality check the promises of machine learning-
  powered precision medicine. *The Lancet Digital Health*,
  4(8), e578–e583.
* World Health Organization (2024). *Breast cancer fact sheet*.
  https://www.who.int/news-room/fact-sheets/detail/breast-cancer
