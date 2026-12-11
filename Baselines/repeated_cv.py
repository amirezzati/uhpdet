"""5 x 10-fold repeated cross-validation with 95% CIs for every baseline.

Same protocol as Appendix F (Table 13) of the paper, applied to each baseline's
single native score:

  * data: Results/Baselines/<model>/<benchmark>/baseline_scores.csv
    (500 yes + 500 no questions, label = hal_label)
  * image-level grouping: StratifiedGroupKFold, groups = source image
  * classifier pool: the nine families and grids of Framework/classifier.py
  * tuning: hyperparameters + family are selected ONCE per (setting, baseline)
    by grouped 5-fold GridSearchCV on validation AUC-ROC, then reused across folds
  * evaluation: 5 repeats x 10 folds (seeds 42..46) = 50 held-out folds; the folds
    are computed once per setting, so all baselines share identical folds
  * decision threshold (for ACC / balanced ACC / F1): maximises accuracy on
    out-of-fold predictions inside the training part of each fold
  * reported: mean, SD, 95% t-CI over the 50 folds (as in Table 13), plus the
    Nadeau-Bengio corrected CI and corrected t-test against chance (AUC = 0.5)

    python Baselines/repeated_cv.py                      # all models / benchmarks / baselines
    python Baselines/repeated_cv.py --model qwen --benchmark AMBER --baseline AvgProb NLI
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RESULTS_DIR = Path(__file__).resolve().parent.parent / "Results" / "Baselines"
MODELS = ["blip", "qwen", "internvl"]
MODEL_NAMES = {"blip": "InstructBLIP-7B", "qwen": "Qwen2.5-VL", "internvl": "InternVL-4B"}
BENCHMARKS = ["AMBER", "PHD"]
BASELINES = ["AvgProb", "AvgEnt", "MaxProb", "MaxEnt", "P_True", "SeqLogProb", "TokenSAR",
             "QA", "BERTScore", "Unigram", "NLI", "VL-Uncertainty"]
METRICS = ["auc_roc", "auc_pr", "accuracy", "balanced_accuracy", "f1"]


def model_catalog(seed: int = 42) -> Dict[str, tuple]:
    """Identical to Framework/classifier.py::build_model_catalog."""
    from xgboost import XGBClassifier
    return {
        "Logistic Regression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l2"]}),
        "Ridge Classifier": (
            Pipeline([("scaler", StandardScaler()), ("clf", RidgeClassifier())]),
            {"clf__alpha": [0.1, 1, 10]}),
        "SVM (RBF)": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, class_weight="balanced", random_state=seed))]),
            {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", "auto"]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=seed, class_weight="balanced"),
            {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10], "ccp_alpha": [0.0, 0.01, 0.1]}),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, class_weight="balanced"),
            {"n_estimators": [100, 200], "max_depth": [5, 10, None], "min_samples_split": [2, 5, 10],
             "max_features": ["sqrt", "log2"]}),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=seed),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 5], "subsample": [0.8, 1.0]}),
        "AdaBoost": (
            AdaBoostClassifier(random_state=seed),
            {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 1]}),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=seed),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 5, 7], "subsample": [0.8, 1.0]}),
        "XGBoost (Linear)": (
            XGBClassifier(booster="gblinear", eval_metric="logloss", random_state=seed),
            {"learning_rate": [0.01, 0.05, 0.1], "reg_alpha": [0, 0.1, 1], "reg_lambda": [0, 0.1, 1]}),
    }


def _score_method(est) -> str:
    return "predict_proba" if hasattr(est, "predict_proba") else "decision_function"


def _scores(est, X) -> np.ndarray:
    return est.predict_proba(X)[:, 1] if hasattr(est, "predict_proba") else est.decision_function(X)


def _best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    cands = np.unique(s)
    accs = [accuracy_score(y, (s >= t).astype(int)) for t in cands]
    return float(cands[int(np.argmax(accs))])


def tune(X, y, groups, seed: int, n_jobs: int, families: List[str] | None = None):
    """Grouped 5-fold grid search for every family; returns all results and the winner."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    out = {}
    for name, (est, grid) in model_catalog(seed).items():
        if families and name not in families:
            continue
        gs = GridSearchCV(est, grid, cv=cv, scoring="roc_auc", n_jobs=n_jobs)
        try:
            gs.fit(X, y, groups=groups)
        except Exception as e:  # e.g. a family failing on a constant feature
            print(f"    tuning failed for {name}: {e}")
            continue
        out[name] = {"cv_auc": float(gs.best_score_), "params": gs.best_params_, "estimator": gs.best_estimator_}
    best = max(out, key=lambda k: out[k]["cv_auc"])
    return out, best


def make_folds(y, groups, repeats: int, n_splits: int, seed: int):
    folds = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            folds.append({"repeat": r, "fold": k, "train": tr, "test": te})
    return folds


def evaluate_folds(estimator, X, y, groups, valid, folds, seed: int) -> List[Dict]:
    res = []
    for f in folds:
        tr = f["train"][valid[f["train"]]]
        te = f["test"][valid[f["test"]]]
        row = {"repeat": f["repeat"], "fold": f["fold"], "n_train": int(len(tr)), "n_test": int(len(te))}
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            res.append({**row, **{m: None for m in METRICS}})
            continue
        est = clone(estimator).fit(X[tr], y[tr])
        s_te = _scores(est, X[te])
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        oof = cross_val_predict(clone(estimator), X[tr], y[tr], groups=groups[tr], cv=inner,
                                method=_score_method(est))
        oof = oof[:, 1] if oof.ndim == 2 else oof
        thr = _best_threshold(y[tr], oof)
        pred = (s_te >= thr).astype(int)
        res.append({**row, "threshold": thr,
                    "auc_roc": float(roc_auc_score(y[te], s_te)),
                    "auc_pr": float(average_precision_score(y[te], s_te)),
                    "accuracy": float(accuracy_score(y[te], pred)),
                    "balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
                    "f1": float(f1_score(y[te], pred, zero_division=0))})
    return res


def summarize(folds: List[Dict]) -> Dict:
    out = {}
    for m in METRICS:
        v = np.array([f[m] for f in folds if f.get(m) is not None], dtype=float)
        k = len(v)
        if k < 2:
            out[m] = {"mean": None, "sd": None, "ci95": [None, None], "ci95_nb": [None, None], "k": k}
            continue
        mean, sd = float(v.mean()), float(v.std(ddof=1))
        tcrit = stats.t.ppf(0.975, k - 1)
        half = tcrit * sd / np.sqrt(k)
        ratio = np.mean([f["n_test"] / f["n_train"] for f in folds])
        half_nb = tcrit * sd * np.sqrt(1.0 / k + ratio)
        out[m] = {"mean": mean, "sd": sd, "ci95": [mean - half, mean + half],
                  "ci95_nb": [mean - half_nb, mean + half_nb], "k": k}
        if m == "auc_roc":
            se_nb = sd * np.sqrt(1.0 / k + ratio)
            t_nb = (mean - 0.5) / se_nb if se_nb > 0 else float("inf")
            out[m]["nb_t_vs_chance"] = float(t_nb)
            out[m]["nb_p_vs_chance"] = float(2 * stats.t.sf(abs(t_nb), k - 1))
    return out


def run_setting(model: str, benchmark: str, baselines: List[str], args) -> List[Dict]:
    csv = RESULTS_DIR / model / benchmark / "baseline_scores.csv"
    if not csv.exists():
        print(f"[skip] {csv} not found")
        return []
    df = pd.read_csv(csv)
    y = df["hal_label"].astype(int).to_numpy()
    groups = pd.factorize(df["image"])[0]
    folds = make_folds(y, groups, args.repeats, args.folds, args.seed)
    out_dir = RESULTS_DIR / "CV" / f"{model}_{benchmark}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {model}/{benchmark}: n={len(df)}, hallucination rate={y.mean():.3f}, "
          f"{len(np.unique(groups))} images, {len(folds)} folds ===")

    rows = []
    for b in baselines:
        if b not in df.columns or df[b].isna().all():
            print(f"  [skip] {b}: no scores")
            continue
        x = pd.to_numeric(df[b], errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(x)
        X = x.reshape(-1, 1)
        tuned, best = tune(X[valid], y[valid], groups[valid], args.seed, args.n_jobs)
        result = {
            "model": model, "benchmark": benchmark, "baseline": b,
            "n": int(valid.sum()), "n_dropped_nan": int((~valid).sum()), "positive_rate": float(y[valid].mean()),
            "selected_classifier": best,
            "tuning": {k: {"cv_auc": v["cv_auc"], "params": v["params"]} for k, v in tuned.items()},
        }
        families = list(tuned) if args.all_families else [best]
        result["per_classifier"] = {}
        for fam in families:
            fr = evaluate_folds(tuned[fam]["estimator"], X, y, groups, valid, folds, args.seed)
            result["per_classifier"][fam] = {"summary": summarize(fr), "folds": fr}
        result["summary"] = result["per_classifier"][best]["summary"]
        with open(out_dir / f"{b}.json", "w") as f:
            json.dump(result, f, indent=2)
        s = result["summary"]["auc_roc"]
        print(f"  {b:15s} [{best:20s}] AUC-ROC {s['mean']:.3f} ± {s['sd']:.3f}  CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
              f"  AUC-PR {result['summary']['auc_pr']['mean']:.3f}")
        rows.append(result)
    return rows


def write_summary(all_rows: List[Dict]) -> None:
    """Collect every per-baseline JSON on disk (not only this run) into summary tables."""
    results = []
    for p in sorted((RESULTS_DIR / "CV").glob("*_*/*.json")):
        with open(p) as f:
            results.append(json.load(f))
    if not results:
        return
    flat = []
    for r in results:
        row = {"benchmark": r["benchmark"], "model": r["model"], "baseline": r["baseline"], "n": r["n"],
               "classifier": r["selected_classifier"]}
        for m in METRICS:
            s = r["summary"][m]
            row[f"{m}_mean"], row[f"{m}_sd"] = s["mean"], s["sd"]
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = s["ci95"]
            row[f"{m}_nb_ci_low"], row[f"{m}_nb_ci_high"] = s["ci95_nb"]
        row["auc_roc_nb_p_vs_chance"] = r["summary"]["auc_roc"].get("nb_p_vs_chance")
        flat.append(row)
    df = pd.DataFrame(flat)
    order = {b: i for i, b in enumerate(BASELINES)}
    df["_m"] = df["model"].map({m: i for i, m in enumerate(MODELS)})
    df["_b"] = df["baseline"].map(order)
    df = df.sort_values(["benchmark", "_m", "_b"]).drop(columns=["_m", "_b"])
    df.to_csv(RESULTS_DIR / "CV" / "summary.csv", index=False)
    with open(RESULTS_DIR / "CV" / "summary.json", "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    def fmt(r, m):
        return f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_sd']:.3f}"

    lines = ["| Benchmark | LVLM | Baseline | AUC-ROC | 95% CI | AUC-PR | ACC |", "|---|---|---|---|---|---|---|"]
    tex = []
    for _, r in df.iterrows():
        ci = f"[{r['auc_roc_ci_low']:.3f}, {r['auc_roc_ci_high']:.3f}]"
        lines.append(f"| {r['benchmark']} | {MODEL_NAMES[r['model']]} | {r['baseline']} | {fmt(r, 'auc_roc')} | {ci} "
                     f"| {fmt(r, 'auc_pr')} | {fmt(r, 'accuracy')} |")
        name = r["baseline"].replace("_", r"\_")
        tex.append(f"{r['benchmark']} & {MODEL_NAMES[r['model']]} & {name} & "
                   f"${r['auc_roc_mean']:.3f} \\pm {r['auc_roc_sd']:.3f}$ & "
                   f"$[{r['auc_roc_ci_low']:.3f},\\,{r['auc_roc_ci_high']:.3f}]$ & "
                   f"${r['auc_pr_mean']:.3f} \\pm {r['auc_pr_sd']:.3f}$ \\\\")
    (RESULTS_DIR / "CV" / "summary.md").write_text("\n".join(lines) + "\n")
    (RESULTS_DIR / "CV" / "summary_table13_rows.tex").write_text("\n".join(tex) + "\n")
    print(f"\nSummary written to {RESULTS_DIR / 'CV'} (summary.csv / .json / .md / _table13_rows.tex)")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--benchmark", nargs="+", default=BENCHMARKS, choices=BENCHMARKS)
    p.add_argument("--baseline", nargs="+", default=BASELINES, choices=BASELINES)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--all-families", action="store_true",
                   help="also evaluate every tuned classifier family on the same 50 folds")
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    for m in args.model:
        for b in args.benchmark:
            rows += run_setting(m, b, args.baseline, args)
    write_summary(rows)


if __name__ == "__main__":
    main()
