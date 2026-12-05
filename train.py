"""Read the Kaggle credit risk dataset, train an XGBoost model and report test results."""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from risk import (
    APPROVE_DEFAULT_COST,
    DECLINE_NONDEFAULT_COST,
    HIGH_CUTOFF,
    LOW_CUTOFF,
    REVIEW_COST,
    make_features,
)

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SEED = 42


DATA_PATH = Path(__file__).resolve().parent / "data" / "credit_risk_dataset.csv"
MODEL_FILENAME = "kaggle_model.json"


def load_data():
    raw = pd.read_csv(DATA_PATH)
    applications = raw.drop_duplicates().copy()
    # Preserve unknown employment length and treat implausible values as unknown.
    employment = applications["person_emp_length"]
    applications["person_emp_length"] = employment.where(employment.between(0, 70))
    applications = applications.rename(columns={
        "person_income": "annual_income",
        "loan_amnt": "loan_amount",
        "person_emp_length": "employment_years",
        "cb_person_cred_hist_length": "credit_history_years",
    })
    applications["prior_default"] = applications["cb_person_default_on_file"].map({
        "Y": True,
        "N": False,
    })
    return applications, len(raw)


def evaluate(labels, probabilities):
    low = probabilities < LOW_CUTOFF
    high = probabilities >= HIGH_CUTOFF
    medium = ~(low | high)
    baseline_high = probabilities >= 0.5

    approved_defaults = int((low & (labels == 1)).sum())
    declined_nondefaults = int((high & (labels == 0)).sum())
    reviews = int(medium.sum())
    baseline_approved_defaults = int((~baseline_high & (labels == 1)).sum())
    baseline_declined_nondefaults = int((baseline_high & (labels == 0)).sum())

    return {
        "test_rows": len(labels),
        "test_default_rate": round(float(labels.mean()), 4),
        "roc_auc": round(roc_auc_score(labels, probabilities), 4),
        "average_precision": round(average_precision_score(labels, probabilities), 4),
        "brier_score": round(brier_score_loss(labels, probabilities), 4),
        "cost_policy": {
            "low": int(low.sum()),
            "medium": reviews,
            "high": int(high.sum()),
            "approved_defaults": approved_defaults,
            "declined_nondefaults": declined_nondefaults,
            "cost": (approved_defaults * APPROVE_DEFAULT_COST
                     + declined_nondefaults * DECLINE_NONDEFAULT_COST
                     + reviews * REVIEW_COST),
        },
        "fixed_0_5_policy": {
            "approved_defaults": baseline_approved_defaults,
            "declined_nondefaults": baseline_declined_nondefaults,
            "cost": (baseline_approved_defaults * APPROVE_DEFAULT_COST
                     + baseline_declined_nondefaults * DECLINE_NONDEFAULT_COST),
        },
    }


def main():
    applications, raw_rows = load_data()
    labels = applications["loan_status"]
    features = make_features(applications)
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    model = XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.06,
        objective="binary:logistic", random_state=SEED, n_jobs=2,
    )
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(test_x)[:, 1]
    report = {
        "raw_rows": raw_rows,
        "duplicate_rows_removed": raw_rows - len(applications),
        "train_rows": len(train_y),
        "unknown_employment_rows": int(applications["employment_years"].isna().sum()),
        **evaluate(test_y.to_numpy(), probabilities),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    model.save_model(ARTIFACTS / MODEL_FILENAME)
    report_text = json.dumps(report, indent=2)
    (ARTIFACTS / "metrics.json").write_text(report_text + "\n")
    print(report_text)


if __name__ == "__main__":
    main()
