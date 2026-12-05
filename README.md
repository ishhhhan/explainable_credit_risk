# Explainable Credit Risk Decisioning System

A student machine learning project that takes a fictional loan application, estimates its probability of default, assigns a Low, Medium, or High risk band, and shows how each feature moved the estimate. It uses Python, scikit-learn, XGBoost, SHAP, FastAPI, Pydantic, Streamlit, and Docker.

The bundled [Kaggle Credit Risk Dataset by Lao Tse](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) is listed as CC0 and described by its uploader as simulating credit bureau data. The decision costs are illustrative. Use this project as a learning demo with fictional applications. Its results cannot establish performance, fairness, or suitability for actual lending.

## Quick start

Use Python 3.14. If XGBoost reports a missing OpenMP library on macOS, install it with `brew install libomp` if you use Homebrew, or use the Docker option below.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m uvicorn api:app
```

On Windows, create the environment with `py -3.14 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Then use the same install, training, and launch commands.

Open [the API playground](http://127.0.0.1:8000/docs) to try `POST /predict`. For the dashboard, open a second terminal in this folder, activate the same environment, then run:

```bash
python -m streamlit run dashboard.py
```

Open [the dashboard](http://localhost:8501) and click **Estimate risk**. Try changing one input at a time to see how the score and individual SHAP contributions move. Train again when you change the generator or model settings, and restart the API to load the new model.

## Run with Docker

With Docker and Compose installed, run this from the project folder:

```bash
docker compose up --build
```

The image trains the model during the build. Compose starts the API first, then starts the dashboard after the API passes its health check. The dashboard and API playground use the same local URLs as above. Stop the containers with `docker compose down`.

## Try the API from a terminal

```bash
curl http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"annual_income":60000,"loan_amount":15000,"employment_years":null,"credit_history_years":6,"prior_default":false}'
```

The response has a probability from 0 to 1, the risk band, the two cutoffs, the SHAP baseline and each feature's value and signed contribution. Invalid inputs return HTTP 422. Use the same currency for all monetary inputs.

## How the bands work

| Risk band | Model estimate | Illustrative action |
| --- | --- | --- |
| Low | Below 10% | Approve |
| Medium | 10% up to one third | Send for review |
| High | At least one third | Decline |

A missed default costs 10 units, a review costs 1 unit, and declining a borrower who would repay costs 1.5 units. The policy picks the lowest expected cost. A tie goes to the higher risk band. The model outputs a probability estimate and the policy turns it into a band. The app displays the band for demonstration.

## Example test results

| Metric | Result |
| --- | ---: |
| ROC-AUC | 0.778 |
| Average precision | 0.566 |
| Brier score | 0.130 |
| Cost under the three-band policy | 5,706.0 units |
| Cost under the fixed 50% policy | 8,873.0 units |

The three-band policy sent 3,315 of 6,484 test applications to review. These results reflect the synthetic data and the assumed costs, including a flat cost per review.

## Files

| File | Role |
| --- | --- |
| `train.py` | Loads and cleans the Kaggle CSV, splits it, fits XGBoost, and compares policies on the held-out set |
| `data/credit_risk_dataset.csv` | Original Kaggle CSV (CC0) |
| `risk.py` | Shares feature formulas and thresholds between training and prediction |
| `api.py` | Loads the model, validates requests, and returns predictions with SHAP explanations |
| `dashboard.py` | Takes form inputs and displays the API result with a signed bar chart |
| `requirements.txt` | Python package requirements |
| `Dockerfile`, `compose.yaml` | Build and launch the API and dashboard as containers |
| `WALKTHROUGH.md` | Beginner's guide from data generation through GitHub upload |

Training creates `artifacts/kaggle_model.json` and `artifacts/metrics.json`. Git ignores this folder. The metrics report includes ROC-AUC, average precision, Brier score, and simulated policy costs on the same 6,484 test applications. See the [walkthrough](WALKTHROUGH.md) for how to read each result.
