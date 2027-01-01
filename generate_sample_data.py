"""Create a deterministic, synthetic telecom customer churn dataset."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pandas as pd


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)

    def choice(values: list[str], weights: list[float] | None = None) -> str:
        return rng.choices(values, weights=weights, k=1)[0]

    records = []
    for index in range(1, rows + 1):
        tenure = rng.randint(0, 72)
        contract = choice(["Month-to-month", "One year", "Two year"], [0.55, 0.22, 0.23])
        internet = choice(["DSL", "Fiber optic", "No"], [0.36, 0.44, 0.20])
        support = "No internet service" if internet == "No" else choice(["Yes", "No"], [0.30, 0.70])
        security = "No internet service" if internet == "No" else choice(["Yes", "No"], [0.34, 0.66])
        payment = choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            [0.34, 0.18, 0.25, 0.23],
        )
        senior = rng.choices([0, 1], [0.84, 0.16])[0]
        partner = choice(["Yes", "No"], [0.48, 0.52])
        dependents = "Yes" if partner == "Yes" and rng.random() < 0.45 else "No"
        phone = choice(["Yes", "No"], [0.91, 0.09])
        multiple = "No phone service" if phone == "No" else choice(["Yes", "No"], [0.45, 0.55])
        online_backup = "No internet service" if internet == "No" else choice(["Yes", "No"], [0.38, 0.62])
        device = "No internet service" if internet == "No" else choice(["Yes", "No"], [0.37, 0.63])
        stream_tv = "No internet service" if internet == "No" else choice(["Yes", "No"], [0.48, 0.52])
        stream_movies = "No internet service" if internet == "No" else choice(["Yes", "No"], [0.48, 0.52])
        base = {"DSL": 49.0, "Fiber optic": 75.0, "No": 22.0}[internet]
        monthly = round(base + (12 if phone == "Yes" else 0) + (8 if multiple == "Yes" else 0) + rng.uniform(-9, 18), 2)
        total = round(monthly * tenure + rng.uniform(-20, 20), 2) if tenure else 0.0
        logit = (
            -2.35
            + (1.15 if contract == "Month-to-month" else 0)
            + (0.75 if tenure < 12 else 0)
            + (0.60 if support == "No" else 0)
            + (0.52 if payment == "Electronic check" else 0)
            + (0.30 if monthly > 78 else 0)
            + (0.35 if internet == "Fiber optic" else 0)
            - (0.75 if contract == "Two year" else 0)
            - (0.25 if partner == "Yes" else 0)
        )
        churn_probability = 1 / (1 + math.exp(-logit))
        churn = "Yes" if rng.random() < churn_probability else "No"
        records.append(
            {
                "customerID": f"DEMO{index:05d}",
                "gender": choice(["Female", "Male"]),
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device,
                "TechSupport": support,
                "StreamingTV": stream_tv,
                "StreamingMovies": stream_movies,
                "Contract": contract,
                "PaperlessBilling": choice(["Yes", "No"], [0.65, 0.35]),
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
                "Churn": churn,
            }
        )
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sample_telco_customers.csv"))
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.rows < 100:
        parser.error("--rows must be at least 100 for a useful train/test demonstration")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(args.rows, args.seed).to_csv(args.output, index=False)
    print(f"Wrote {args.rows:,} synthetic customers to {args.output}")


if __name__ == "__main__":
    main()
