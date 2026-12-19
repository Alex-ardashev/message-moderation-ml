import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from api import app, model
from model import decision, predict
from monitor import collect, metrics, psi, sample
from retrain import cycle, release_checks


def test_thresholds():
    assert decision(0, model) == "accept"
    assert decision(model["review"], model) == "review"
    assert decision(model["reject"], model) == "reject"
    assert predict("12345", model)["action"] == "review"


def test_api():
    async def check():
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            for text in ["  ", "x" * 501]:
                assert (
                    await client.post("/score", json={"text": text})
                ).status_code == 422
            text = "Can we meet tomorrow?"
            response = await client.post("/score", json={"text": text})
            assert response.json() == predict(text, model)

    asyncio.run(check())


def test_weights_and_sampling():
    df = pd.DataFrame(
        {
            "predicted": [True, False, True],
            "truth": [1, 1, 0],
            "probability": [1, 0.1, 1],
        }
    )
    assert metrics(df)["f1"] == pytest.approx(2 / 13)
    assert metrics(df, False)["f1"] == 0.5
    assert {0, 2} <= set(sample(df).index)
    assert sample(df).equals(sample(df))


@pytest.mark.parametrize(
    "labels",
    [
        pd.Series([1]),
        pd.Series([1, 0], index=[0, 0]),
        pd.Series([1, 2]),
        pd.Series([1, 0], index=[0, 2]),
    ],
)
def test_bad_verdicts(labels):
    with pytest.raises(ValueError):
        collect(pd.DataFrame(index=[0, 1]), labels)


def test_shift():
    assert psi([10, 0], [10, 0]) == 0
    assert psi([10, 0], [0, 10]) > 0.2


def test_training_gate():
    assert cycle(model, {"replay": [("Hello", 0)]})["decision"] == "wait"
    base = {
        "f1": 0.6,
        "reject_precision": 0.91,
        "reject_count": 300,
        "review_rate": 0.1,
        "accept_miss_rate": 0.02,
    }
    improved = {**base, "f1": 0.61}
    assert all(release_checks(base, improved).values())
    assert not all(
        release_checks(base, {**improved, "reject_precision": 0.89}).values()
    )


def test_published_audit():
    report = json.loads(Path("reports/audit.json").read_text())
    assert sum(r["volume"] for r in report["routing"].values()) == report["n"]
    assert sum(r["labels"] for r in report["routing"].values()) == report["labels"]
    assert len(report["timeline"]) * 2000 == report["n"]
