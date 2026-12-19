import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import json
from pathlib import Path

import mlflow
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from dataset import REVISION, SEED
from model import LENGTH_BINS, SCORE_BINS, predict, term_id


def tracking():
    Path("state").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "sqlite:///state/mlflow.db")
    )
    mlflow.set_experiment("message-moderation")


def histogram(values, edges):
    return np.bincount(
        np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1
    ).tolist()


def evaluate(scores, labels, model, actions):
    alert = scores >= model["cutoff"]
    reject = actions == "reject"
    accept = actions == "accept"
    tp = int(labels[alert].sum())
    return dict(
        f1=2 * tp / max(1, int(alert.sum() + labels.sum())),
        precision=tp / max(1, int(alert.sum())),
        recall=tp / max(1, int(labels.sum())),
        average_precision=float(average_precision_score(labels, scores)),
        reject_precision=float(labels[reject].mean()) if reject.any() else 0,
        reject_count=int(reject.sum()),
        accept_miss_rate=float(labels[accept].mean()) if accept.any() else 0,
        review_rate=float((~(reject | accept)).mean()),
        positives=int(labels.sum()),
        n=len(labels),
    )


def scores_for(model, rows):
    results = [predict(t, model) for t, _ in rows]
    return (
        np.array([r["score"] for r in results]),
        np.array([y for _, y in rows]),
        np.array([r["action"] for r in results]),
    )


def assess(model, rows):
    scores, labels, actions = scores_for(model, rows)
    return evaluate(scores, labels, model, actions)


def fit(data, order, version, weights=None):
    texts, labels = zip(*data["train"])
    vector = TfidfVectorizer(
        token_pattern=r"[a-z]+",
        ngram_range=(1, order),
        sublinear_tf=True,
        max_features=40000,
        min_df=8,
    )
    x = vector.fit_transform(texts)
    clf = LogisticRegression(C=4, solver="liblinear", random_state=SEED, max_iter=200)
    clf.fit(x, labels, sample_weight=weights)

    def raw(rows):
        t, y = zip(*rows)
        return clf.decision_function(vector.transform(t)).reshape(-1, 1), np.array(y)

    calibration = LogisticRegression(C=100, random_state=SEED).fit(*raw(data["cal"]))
    x_tune, y = raw(data["tune"])
    scores = calibration.predict_proba(x_tune)[:, 1]
    p, r, cut = precision_recall_curve(y, scores)
    f = 2 * p * r / np.maximum(p + r, 1e-10)
    cutoff = float(cut[f[:-1].argmax()])
    # Choose the widest reject band with >=90% precision and at least 100 examples.
    valid = np.flatnonzero(
        (p[:-1] >= 0.9)
        & (r[:-1] * y.sum() / np.maximum(p[:-1], 1e-9) >= 100)
        & (cut >= cutoff)
    )
    reject = float(cut[valid[0]]) if valid.size else 1.0
    slope = calibration.coef_[0, 0]
    terms = {
        term_id(t): [round(float(a), 7), round(float(b * slope), 7)]
        for t, a, b in zip(vector.get_feature_names_out(), vector.idf_, clf.coef_[0])
    }
    assert len(terms) == len(vector.vocabulary_)
    model = dict(
        order=order,
        version=version,
        cutoff=cutoff,
        review=min(0.10, cutoff),
        reject=reject,
        bias=float(clf.intercept_[0] * slope + calibration.intercept_[0]),
        weights=terms,
        reference=dict(
            length=histogram([len(t) for t, _ in data["tune"]], LENGTH_BINS),
            score=histogram(scores, SCORE_BINS),
        ),
    )
    np.testing.assert_allclose(
        scores_for(model, data["tune"][:250])[0], scores[:250], atol=1e-6
    )
    return model, assess(model, data["tune"])


def experiment(data, order, version, weights=None):
    with mlflow.start_run(run_name=version) as run:
        mlflow.log_params(
            dict(
                seed=SEED,
                train_n=len(data["train"]),
                ngram_max=order,
                C=4,
                calibration="sigmoid",
                dataset_revision=REVISION,
            )
        )
        model, metrics = fit(data, order, version, weights)
        mlflow.log_params({k: model[k] for k in ("review", "reject", "cutoff")})
        mlflow.log_metrics({"tune_" + k: v for k, v in metrics.items()})
        mlflow.log_dict(model, "model.json")
        return model, metrics, run.info.run_id


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def export_best(candidates, test):
    best, _, run_id = max(candidates, key=lambda row: row[1]["f1"])
    result = assess(best, test)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"test_" + k: v for k, v in result.items()})
    Path("artifacts").mkdir(exist_ok=True)
    save(Path("artifacts/model.json"), best)
    report = dict(
        revision=REVISION,
        selected=best["version"],
        test=result,
        experiments=[
            dict(version=m["version"], run_id=i, tune=metrics)
            for m, metrics, i in candidates
        ],
    )
    Path("artifacts/metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return best, result
