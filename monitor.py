"""Simulate a review queue. The sampler sees scores and IDs, never the labels."""

import numpy as np
import pandas as pd

from dataset import SEED
from model import LENGTH_BINS, RATES, SCORE_BINS, predict
from train import histogram


def events(model, rows):
    return pd.DataFrame(
        [
            dict(
                message_id=i,
                batch=i // 2000 + 1,
                length=len(text),
                **predict(text, model),
            )
            for i, (text, _) in enumerate(rows)
        ]
    ).set_index("message_id")


def sample(frame, seed=SEED):
    return frame.loc[
        np.random.default_rng(seed).random(len(frame)) < frame.probability
    ].copy()


def verdicts(queue, rows):
    # Simulate the external tool returning one human verdict per requested ID.
    return pd.Series({i: rows[i][1] for i in queue.index}, name="truth", dtype=int)


def collect(queue, labels):
    if (
        not labels.index.is_unique
        or not queue.index.is_unique
        or set(labels.index) != set(queue.index)
        or not labels.isin([0, 1]).all()
    ):
        raise ValueError("Require one binary verdict per sampled ID and no other IDs")
    return queue.join(labels)


def metrics(frame, weighted=True):
    w = 1 / frame.probability if weighted else np.ones(len(frame))
    actual = frame.truth.to_numpy(dtype=bool)
    alert = frame.predicted.to_numpy(dtype=bool)
    tp = w[actual & alert].sum()

    def rate(a, b):
        return float(a / b) if b else 0.0

    return dict(
        precision=rate(tp, w[alert].sum()),
        recall=rate(tp, w[actual].sum()),
        f1=rate(2 * tp, w[alert].sum() + w[actual].sum()),
    )


def routing(frame, audit):
    out = []
    for action, p in RATES.items():
        subset = audit[audit.action == action]
        out.append(
            dict(
                action=action,
                volume=int((frame.action == action).sum()),
                probability=p,
                labels=len(subset),
                toxic=int(subset.truth.sum()),
                toxic_share=float(subset.truth.mean()),
            )
        )
    return pd.DataFrame(out).set_index("action")


def psi(expected, observed):
    def distribution(counts):
        smooth = np.asarray(counts, dtype=float) + 0.5
        return smooth / smooth.sum()

    a, b = distribution(expected), distribution(observed)
    return float(np.sum((b - a) * np.log(b / a)))


def drift(model, frame):
    return {
        col: psi(model["reference"][col], histogram(frame[col], bins))
        for col, bins in (("length", LENGTH_BINS), ("score", SCORE_BINS))
    }


def replay(model, rows, stress):
    frame = events(model, rows)
    queue = sample(frame)
    audit = collect(queue, verdicts(queue, rows))
    full = collect(frame, verdicts(frame, rows))
    comparison = {
        "Unweighted": metrics(audit, False),
        "Weighted": metrics(audit),
        "All labels": metrics(full, False),
    }
    timeline = []
    for b, subset in frame.groupby("batch"):
        labelled = audit[audit.batch == b]
        timeline.append(dict(batch=int(b), **metrics(labelled), **drift(model, subset)))
    shifted = events(
        model, sorted(stress, key=lambda row: len(row[0]), reverse=True)[:2000]
    )
    draws = [metrics(sample(full, s))["f1"] for s in range(1000, 1200)]
    return dict(
        n=len(frame),
        labels=len(audit),
        comparison=comparison,
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        timeline=timeline,
        routing=routing(frame, audit).to_dict("index"),
        baseline=drift(model, frame),
        stress=drift(model, shifted),
    )
