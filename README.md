# Message moderation

**Can a small review sample reveal when a classifier makes unsafe decisions?**

I trained two classifiers from scratch on 180,000 public comments. I then simulated a review queue for 24,000 other comments. The audit found **52 non-toxic comments among 439 proposed rejections**. A retrained model also missed the precision target. I kept the original model for further study and recommend human review before rejection.

This is an offline case study. It uses public data and simulated routing decisions. No company messages, internal rules or production services are involved.

## Read the notebooks

Each notebook includes the outputs from a completed run. GitHub displays the results without setup.

| Notebook | Question | Method |
| --- | --- | --- |
| [01 · Training](01-training.ipynb) | Do word pairs help? | TF–IDF, logistic regression, probability calibration, threshold selection and MLflow |
| [02 · Monitoring](02-monitoring.ipynb) | Which errors do reviewers miss? | Sampling, verdict matching, weighted metrics and a controlled drift test |
| [03 · Retraining](03-retraining.ipynb) | Should a new model replace the original? | Automatic retraining trigger, five release checks and an in-memory FastAPI test |

## Quality dashboard

![Weighted F1 by batch and the effect of unequal sampling on F1](reports/quality.png)

The classifier uses a binary cutoff of 0.315 for F1. The routing policy uses separate thresholds. It proposes acceptance below 0.10, review up to 0.815 and rejection above that boundary. The model sends messages with no known terms for review. The stored thresholds have full precision.

| Evaluation group | Messages | Precision | Recall | F1 | Precision of proposed rejections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent test | 20,000 | 68.8% | 62.6% | 0.656 | 88.7% |
| Audit estimate | 5,345 sampled | 67.1% | 62.4% | 0.647 | 88.2% |
| Full replay check | 24,000 | 67.6% | 60.1% | 0.636 | — |

The audit and the test use different comments. For the replay, the complete labels let us check the audit estimate. The middle 95% of 200 repeated audit estimates ranged from **0.616 to 0.658 F1**. This measures sampling variation on a fixed population.

## Decisions and drift

![Review volume, sampling rates, errors and population stability index](reports/operations.png)

- **Collect verdicts.** Sample 10% of acceptances and 60% of rejections. Include every review. Join the original human labels by message ID. Reject incomplete or duplicate returns.
- **Estimate quality.** Weight each sampled case by the inverse of its inclusion probability. Calculate precision, recall and F1 from weighted counts. The toxic share within each route uses the observed verdicts because the sampling rate is constant there.
- **Detect drift.** Compare message lengths and scores with the tuning group. The longest half of a separate 4,000-message sample raised the length alarm. The score distribution changed little. Check for changes in the input source before retraining.
- **Test a replacement.** Start one training cycle with at least 3,000 verdicts and 300 toxic labels. Add only the reviewed cases. Compare the models on 15,000 reserved comments. The candidate improved F1 from 0.6106 to 0.6115. It missed the minimum gain of 0.005 and the rejection precision target of 90%. The other three checks passed. No model is deployed.

[Training metrics](artifacts/metrics.json) · [Audit data](reports/audit.json) · [Release checks](reports/retraining.json)

## Reproduce the study

Use Python 3.12 and a CPU. Run the following commands in a terminal.

```sh
git clone https://github.com/Alex-ardashev/message-moderation-ml.git
cd message-moderation-ml
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r training.txt
python -m pytest -q
```

Open the notebooks in VS Code with the Jupyter extension. Select the local environment and run 01, 02 and 03 in order. The first run downloads about 233 MiB of Parquet data and checks each SHA-256 digest. The repository includes the trained model so you can also start with notebook 02 or 03. The study runs without a GPU or a cloud account.

To compare runs after training, start MLflow from the repository root.

```sh
mlflow ui --backend-store-uri sqlite:///state/mlflow.db --host 127.0.0.1
```

Open the local MLflow page and select `message-moderation`. Compare `tune_f1` for the two initial runs and inspect `checks.json` in the challenger run. MLflow generates new run IDs on each run. Its database and raw comments remain local.

### Optional API check

Notebook 03 sends requests in memory. To check the Docker package separately, run these commands. The container listens on your computer only.

```sh
docker build -t moderation .
docker run --rm -p 127.0.0.1:8000:8000 moderation
```

In a second terminal, submit a test message.

```sh
curl -H 'Content-Type: application/json' -d '{"text":"Can we meet tomorrow?"}' http://127.0.0.1:8000/score
```

The response contains the toxicity score, proposed action, binary prediction, sampling probability and version. The API stores no messages. Stop the container with Ctrl+C.

## Data and limits

[Google Civil Comments](https://huggingface.co/datasets/google/civil_comments) contains public English news comments under CC0. The [dataset description](https://www.tensorflow.org/datasets/catalog/civil_comments) explains the human ratings. A positive label means at least half the raters marked the comment as toxic. The source can contain offensive text.

The pipeline samples one training shard and the validation and test files at a [fixed revision](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d). It removes exact duplicates after case and whitespace normalization. Similar comments and authors can still occur across groups. Random batches cannot establish a trend over time.

The model can confuse criticism of a product with an attack on a seller. It lacks conversation history and does not assess fraud. Before marketplace use, define a policy, measure errors on consented conversations, examine identity-related errors and check reviewer agreement. Use a fresh evaluation group for each release decision.
