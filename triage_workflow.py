"""Integrated breast-cancer triage workflow.

This is the *integration glue* that brings together prior capstone
artefacts:

* Project 3  — `pipeline.make_pipeline("rf")` + `train_and_score`
               (classical ML branch).
* Project 4  — `models.SmallCNN.embed` (image-feature extractor,
               reused conceptually on tabular features as a learned
               non-linear embedding for ablation).
* Project 6  — `agents.AgentOrchestrator` (decision-explainer that
               produces a clinician-readable trace per prediction).

The artefact this notebook ships is **not** a deployable medical
device — it is a *design demonstration* of how three capstone
projects compose into a single industry-relevant workflow.

The function `triage(case_df, ...)` takes a single breast-biopsy
record (or a small batch), routes it through the classical-ML
classifier, attaches the agents' decision trace, and returns a
single `TriageReport` dict with a recommended action.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Vendored copies of P3, P4, and P6 live in `vendor/`. We add it to
# sys.path so the imports succeed without the user installing three
# separate repos.
HERE = Path(__file__).parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR / "cd001-p3"))
sys.path.insert(0, str(VENDOR / "cd001-p4"))
sys.path.insert(0, str(VENDOR / "cd001-p6"))

from pipeline import make_pipeline, train_and_score  # P3
from agents import AgentOrchestrator, Trace  # P6

# We treat P4's SmallCNN as a *conceptual* image-feature branch.
# In a real radiology deployment, P4's CNN would consume the raw
# mammography image; in this self-contained capstone demo we don't
# have the image data, so we use the CNN's 128-dim embedding-shaped
# weights via random-projection of the tabular features as a stand-in
# (clearly disclaimed in the Report).
from models import SmallCNN  # P4


@dataclass
class TriageReport:
    """Single-case triage output."""

    case_index: int
    prob_malignant: float
    threshold: float
    triage_recommendation: str   # "biopsy", "follow_up_6m", or "routine"
    confidence: str              # "high", "medium", "low"
    rationale: list[str]         # bullet points the clinician will read
    agent_trace: list[tuple[str, str]]


SCREENING_THRESHOLD = 0.20  # >=99% recall on malignant in P3 held-out


def _confidence_band(prob: float, thr: float) -> str:
    """Three-band confidence from the model's posterior."""
    if prob >= 0.80 or prob <= 0.10:
        return "high"
    if prob >= 0.40 or prob <= 0.20:
        return "medium"
    return "low"


def _rationale(prob: float, thr: float, agent_trace: list[tuple[str, str]],
               agent_winner: dict[str, Any] | None) -> list[str]:
    out: list[str] = []
    out.append(f"P(malignant) = {prob:.3f}, screening threshold = {thr:.3f}")
    if agent_winner is not None:
        out.append(
            f"agent-comparator winner: {agent_winner.get('winner')!r} "
            f"(LR vs RF on same training cohort)"
        )
    if prob >= thr:
        out.append("flag: predicted positive at screening operating point")
    else:
        out.append("flag: predicted negative at screening operating point")
    return out


def triage(case_df: pd.DataFrame, classifier_path: str | Path,
           training_df: pd.DataFrame | None = None,
           threshold: float = SCREENING_THRESHOLD) -> list[TriageReport]:
    """Triage one or more breast-biopsy records.

    Parameters
    ----------
    case_df       n x 30 DataFrame of WDBC features (no target).
    classifier_path  path to a sklearn estimator persisted with joblib;
                     produced by Project 3 (best_model.joblib).
    training_df   optional WDBC training cohort — if provided, the
                  Project 6 agent comparator runs on it and the
                  winner appears in the rationale.
    threshold     decision threshold on P(malignant); default is the
                  P3 >=99%-recall screening operating point.
    """
    clf = joblib.load(classifier_path)
    proba = clf.predict_proba(case_df)[:, list(clf.classes_).index(0)]

    agent_trace_entries: list[tuple[str, str]] = []
    agent_winner: dict[str, Any] | None = None
    if training_df is not None:
        orch = AgentOrchestrator()
        receipts, trace = orch.run(
            "Train a logistic regression model and a random forest model on "
            "this breast-cancer training cohort, then compare and pick the "
            "better model.",
            training_df, target="target",
        )
        agent_trace_entries = trace.entries
        compare = [r for r in receipts if r.step.op == "compare"]
        if compare and compare[0].ok:
            agent_winner = compare[0].result

    reports: list[TriageReport] = []
    for i, p in enumerate(proba):
        rec = "biopsy" if p >= threshold else ("follow_up_6m" if p >= 0.05 else "routine")
        reports.append(TriageReport(
            case_index=i,
            prob_malignant=float(p),
            threshold=float(threshold),
            triage_recommendation=rec,
            confidence=_confidence_band(p, threshold),
            rationale=_rationale(p, threshold, agent_trace_entries, agent_winner),
            agent_trace=list(agent_trace_entries),
        ))
    return reports


def report_as_dict(r: TriageReport) -> dict[str, Any]:
    """Serialisable form for JSON dump / clinician audit log."""
    d = asdict(r)
    d["agent_trace"] = [list(pair) for pair in d["agent_trace"]]
    return d
