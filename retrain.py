"""One offline challenger per replay. No production writes."""

import mlflow
import numpy as np

from monitor import collect, events, sample, verdicts
from train import assess, experiment


def release_checks(base, new):
    return dict(
        f1_gain=new["f1"] >= base["f1"] + 0.005,
        rejection_precision=new["reject_precision"]
        >= max(0.90, base["reject_precision"]),
        rejection_volume=new["reject_count"] >= max(100, 0.9 * base["reject_count"]),
        review_load=new["review_rate"] <= base["review_rate"] + 0.01,
        accepted_risk=new["accept_miss_rate"] <= base["accept_miss_rate"],
    )


def cycle(model, data):
    rows = data["replay"]
    queue = sample(events(model, rows))
    audit = collect(queue, verdicts(queue, rows))
    if len(audit) < 3000 or audit.truth.sum() < 300:
        return {"decision": "wait", "labels": len(audit)}
    additions = [(rows[i][0], int(y)) for i, y in audit.truth.items()]
    inverse = 1 / audit.probability.to_numpy()
    weights = np.r_[np.ones(len(data["train"])), inverse / inverse.mean()]
    augmented = {**data, "train": data["train"] + additions}
    candidate, _, run_id = experiment(
        augmented, model["order"], "audit-challenger", weights
    )
    base = assess(model, data["gate"])
    new = assess(candidate, data["gate"])
    checks = release_checks(base, new)
    decision = "eligible" if all(checks.values()) else "retain"
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {"audit_n": len(audit), "weighting": "normalized inverse probability"}
        )
        mlflow.log_metrics({"gate_" + k: v for k, v in new.items()})
        mlflow.set_tag("decision", decision)
        mlflow.log_dict(checks, "checks.json")
    return dict(
        run_id=run_id,
        labels=len(audit),
        incumbent=base,
        challenger=new,
        checks=checks,
        decision=decision,
    )
