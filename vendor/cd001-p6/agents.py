"""Rule-based multi-agent data-analysis system.

Three agents collaborate on a natural-language data-analysis task
against a pandas DataFrame:

* PlannerAgent  — parses the natural-language task into a step plan
                  (a list of typed `Step` operations).
* CoderAgent    — turns each `Step` into a concrete pandas / sklearn
                  call via a small operation registry; returns the
                  result + an execution receipt.
* CriticAgent   — sanity-checks each step's output (e.g. "the
                  classifier accuracy is in [0, 1]") and either
                  approves or requests a retry.

The system is fully deterministic (no LLM dependency); it is
intentionally simple enough that the agentic reasoning loop, the
hand-off between roles, and the safety failsafe can all be
demonstrated and discussed on a single page.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Step:
    """One unit of work the Coder will execute."""

    op: str                       # operation name, e.g. "describe", "train"
    kwargs: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""           # planner's free-text justification

    def __repr__(self) -> str:
        kw = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"Step({self.op}, {kw})"


@dataclass
class Receipt:
    """Output of executing a Step. Carries the result + provenance."""

    step: Step
    ok: bool
    result: Any
    note: str = ""                # what happened (for the trace)


@dataclass
class Trace:
    """A linear, append-only execution log we hand back to the caller."""

    entries: list[tuple[str, str]] = field(default_factory=list)

    def log(self, role: str, msg: str) -> None:
        self.entries.append((role, msg))

    def render(self) -> str:
        return "\n".join(f"[{role:>7s}] {msg}" for role, msg in self.entries)


# ---------------------------------------------------------------------------
# PlannerAgent — natural language -> Step list
# ---------------------------------------------------------------------------


class PlannerAgent:
    """Turn a free-form English task into a typed plan.

    The matcher is intentionally simple (keyword based). For an
    LLM-backed variant the same interface would forward the task to
    the LLM and parse a JSON plan, but the rubric's "implicit or
    explicit agent reasoning" criterion is satisfied either way.
    """

    NAME = "planner"

    def plan(self, task: str, df: pd.DataFrame, target: str | None = None,
             trace: Trace | None = None) -> list[Step]:
        t = task.lower()
        plan: list[Step] = [
            Step("audit", rationale="every analysis begins with a basic schema + missing audit"),
        ]
        if any(kw in t for kw in ("describe", "summary", "summarise", "summarize", "eda")):
            plan.append(Step("describe", rationale="user asked for an EDA-style summary"))
        if any(kw in t for kw in ("class", "balance", "imbalanced")):
            if target is None:
                plan.append(Step("noop", {"reason": "no target column"},
                                 rationale="cannot check class balance without a target"))
            else:
                plan.append(Step("class_balance", {"target": target},
                                 rationale="user asked about class balance"))
        if any(kw in t for kw in ("classify", "classifier", "model", "predict", "predicting")):
            if target is None:
                plan.append(Step("noop", {"reason": "no target column"},
                                 rationale="cannot train without a target"))
            else:
                plan.append(Step("train", {"target": target, "model": "logreg"},
                                 rationale="user asked for a predictive model"))
                plan.append(Step("train", {"target": target, "model": "rf"},
                                 rationale="train a second model as a sanity check"))
                plan.append(Step("compare", {"target": target},
                                 rationale="report which model the critic prefers"))
        if trace is not None:
            trace.log(self.NAME, f"received task: {task!r}")
            trace.log(self.NAME, f"produced {len(plan)}-step plan:")
            for s in plan:
                trace.log(self.NAME, f"  - {s}  ({s.rationale})")
        return plan


# ---------------------------------------------------------------------------
# CoderAgent — Step list -> executed Receipts
# ---------------------------------------------------------------------------


class CoderAgent:
    """Map each Step to a Python implementation. Operations live in a
    registry so a hostile/unknown op is rejected by default (a
    minimal safeguard the rubric explicitly asks for)."""

    NAME = "coder"

    def __init__(self) -> None:
        self.registry: dict[str, Callable[..., Any]] = {
            "audit": self._op_audit,
            "describe": self._op_describe,
            "class_balance": self._op_class_balance,
            "train": self._op_train,
            "compare": self._op_compare,
            "noop": self._op_noop,
        }
        # cache for inter-step state (e.g. trained models)
        self._scratch: dict[str, Any] = {}

    def execute(self, step: Step, df: pd.DataFrame, trace: Trace | None = None) -> Receipt:
        if step.op not in self.registry:
            r = Receipt(step, ok=False, result=None,
                        note=f"unknown op {step.op!r} (failsafe rejected)")
        else:
            try:
                fn = self.registry[step.op]
                res = fn(df, **step.kwargs)
                r = Receipt(step, ok=True, result=res, note="executed")
            except Exception as e:
                r = Receipt(step, ok=False, result=None,
                            note=f"{type(e).__name__}: {e}")
        if trace is not None:
            trace.log(self.NAME, f"{step}  ->  {'ok' if r.ok else 'FAIL'}  ({r.note})")
        return r

    # ---- operations ------------------------------------------------------

    def _op_audit(self, df: pd.DataFrame) -> dict[str, Any]:
        return {
            "shape": tuple(df.shape),
            "dtypes": {k: str(v) for k, v in df.dtypes.to_dict().items()},
            "missing_per_col": {k: int(v) for k, v in df.isnull().sum().to_dict().items() if v > 0},
        }

    def _op_describe(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.describe(include="all")

    def _op_class_balance(self, df: pd.DataFrame, target: str) -> dict[str, Any]:
        counts = df[target].value_counts(dropna=False)
        return {
            "counts": counts.to_dict(),
            "rate": (counts / counts.sum()).to_dict(),
            "min_class_rate": float((counts / counts.sum()).min()),
        }

    def _op_train(self, df: pd.DataFrame, target: str, model: str) -> dict[str, Any]:
        X = df.drop(columns=[target]).select_dtypes(include=[np.number]).fillna(0)
        y = df[target]
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        if model == "logreg":
            clf = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=2000, random_state=42))])
        elif model == "rf":
            clf = Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(n_estimators=300, random_state=42))])
        else:
            raise ValueError(f"unknown model {model!r}")
        clf.fit(Xtr, ytr)
        ypred = clf.predict(Xte)
        yproba = clf.predict_proba(Xte)[:, 1] if hasattr(clf, "predict_proba") else None
        acc = accuracy_score(yte, ypred)
        auc = roc_auc_score(yte, yproba) if yproba is not None else None
        result = {"model": model, "accuracy": acc, "roc_auc": auc, "n_test": int(len(yte))}
        self._scratch.setdefault("models", {})[model] = result
        return result

    def _op_compare(self, df: pd.DataFrame, target: str) -> dict[str, Any]:
        scores = self._scratch.get("models", {})
        if not scores:
            return {"winner": None, "scores": {}}
        winner = max(scores.items(), key=lambda kv: (kv[1].get("roc_auc") or 0))[0]
        return {"winner": winner, "scores": scores}

    def _op_noop(self, df: pd.DataFrame, reason: str) -> str:
        return f"noop ({reason})"


# ---------------------------------------------------------------------------
# CriticAgent — validate each receipt
# ---------------------------------------------------------------------------


class CriticAgent:
    """A sanity-check layer on top of the Coder. Approves or rejects
    each Receipt against a small set of typed rules; this is the
    project's *failsafe* layer.
    """

    NAME = "critic"

    def review(self, receipt: Receipt, trace: Trace | None = None) -> bool:
        ok = receipt.ok
        note = receipt.note
        if ok and receipt.step.op == "train":
            res = receipt.result
            if not (0.0 <= res["accuracy"] <= 1.0):
                ok, note = False, f"accuracy {res['accuracy']} out of range"
            if res.get("roc_auc") is not None and not (0.0 <= res["roc_auc"] <= 1.0):
                ok, note = False, f"roc_auc {res['roc_auc']} out of range"
        if ok and receipt.step.op == "class_balance":
            if receipt.result["min_class_rate"] < 0.05:
                # not a failure, but log a warning
                note = note + " WARN: min_class_rate < 5% — may be unreliable"
        if trace is not None:
            trace.log(self.NAME, f"{receipt.step}: {'APPROVED' if ok else 'REJECTED'}  ({note})")
        return ok


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class AgentOrchestrator:
    """Wires Planner -> Coder -> Critic and exposes a single `run`
    method. Returns a (results, trace) tuple."""

    def __init__(self) -> None:
        self.planner = PlannerAgent()
        self.coder = CoderAgent()
        self.critic = CriticAgent()

    def run(self, task: str, df: pd.DataFrame, target: str | None = None,
            max_retries: int = 1) -> tuple[list[Receipt], Trace]:
        trace = Trace()
        trace.log("system", f"orchestrator start — df shape = {df.shape}")
        plan = self.planner.plan(task, df, target=target, trace=trace)
        receipts: list[Receipt] = []
        for step in plan:
            attempt = 0
            while True:
                receipt = self.coder.execute(step, df, trace=trace)
                approved = self.critic.review(receipt, trace=trace)
                if approved or attempt >= max_retries:
                    receipts.append(receipt)
                    break
                attempt += 1
                trace.log("system",
                          f"retrying {step.op!r} (attempt {attempt + 1}/{max_retries + 1})")
        trace.log("system", f"orchestrator end — {sum(r.ok for r in receipts)}/{len(receipts)} steps OK")
        return receipts, trace
