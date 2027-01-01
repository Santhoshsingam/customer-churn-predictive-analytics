# Customer Churn Predictive Analytics

An end to end machine learning workflow that turns customer account and service data into a prioritized retention queue. It cleans telecom style data, engineers tenure features, compares classification models, evaluates performance on a held out split, and exports customer risk scores with suggested retention actions.

> **Demo data note:** `data/sample_telco_customers.csv` is synthetic and contains no real customer records. It makes the project runnable immediately. Treat its metrics as a software demonstration, not evidence of real world model performance. Replace it with an authorized telecom churn dataset before drawing business conclusions.

## Project at a glance

- **Problem:** churn teams often react after customers have already left.
- **Approach:** train and compare a class balanced logistic regression and random forest using a stratified holdout set.
- **Decision output:** score customers, rank them into four risk segments, and export a retention queue.
- **Stack:** Python, pandas, scikit learn, matplotlib.

## Run it

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python churn_pipeline.py --data sample_telco_customers.csv --output outputs
```

The pipeline writes model metrics, scored customers, a prioritized retention queue, a short report, and three charts to `outputs/`.

To regenerate the synthetic example:

```bash
python generate_sample_data.py --output sample_telco_customers.csv --rows 1200
```

## Workflow

```text
Customer CSV → validation and cleanup → tenure feature → stratified split
    → preprocessing + model comparison → holdout evaluation
    → customer risk scores → ranked retention actions + charts
```

1. **Validate and clean:** normalize column names and string values, parse numeric charges, normalize churn labels, and remove customer identifiers from model features.
2. **Engineer a feature:** convert tenure into readable lifecycle bands while retaining numeric tenure.
3. **Prepare safely:** impute missing values and one hot encode categories inside each model pipeline. Fit preprocessing only on the training split to avoid leakage.
4. **Compare models:** fit class balanced logistic regression and random forest models. Select the model with the stronger holdout average precision (area under the precision recall curve).
5. **Evaluate:** report average precision, ROC AUC, precision, recall, F1, and the confusion matrix at a configurable threshold.
6. **Prioritize:** score all input records and create Critical (top 10%), High (next 15%), Medium (next 25%), and Low (remaining 50%) queues. These are relative workload segments, not calibrated probabilities or fixed business thresholds.

## Outputs

| File | What it contains |
|---|---|
| `model_metrics.csv` | Holdout metrics for both candidate models |
| `scored_customers.csv` | Original customer fields plus churn score and segment |
| `retention_queue.csv` | Customers sorted by score, segment, and suggested next action |
| `summary.md` | Dataset size, selected model, holdout metrics, and segment counts |
| `figures/model_comparison.png` | ROC and precision recall curves |
| `figures/confusion_matrix.png` | Holdout confusion matrix at the selected threshold |
| `figures/risk_segments.png` | Customer counts and score distribution by segment |

## Bring your own data

Pass a CSV with a binary churn column. The default target name is `Churn`; use `--target` to change it. Values such as `Yes`/`No`, `True`/`False`, and `1`/`0` are supported. Numeric and categorical predictors are detected automatically. A customer ID column such as `customerID` is retained in exported rows and excluded from training.

```bash
python churn_pipeline.py --data /path/to/authorized_customers.csv --target Churn --output outputs --threshold 0.40
```

Use only data you are authorized to process. Review segment sizes, threshold tradeoffs, and model quality with the people who own the retention campaign before contacting customers. Risk scores support prioritization; they do not explain why a particular customer will leave or prove that an offer will prevent churn.

## Repository layout

```text
pipeline.py               data preparation, modeling, evaluation, reporting
churn_pipeline.py         command line interface
generate_sample_data.py   deterministic synthetic data generator
sample_telco_customers.csv synthetic demo CSV
outputs/                  generated reports and charts (ignored by Git)
```

## Limitations and next steps

- The bundled data is synthetic, so the model's metrics are not a business benchmark.
- The percentile based queue is useful for workload planning, but probabilities require calibration on representative data.
- A real deployment should validate temporal drift, campaign capacity, fairness across customer groups, and the cost of false positives versus missed churners.
- The retention action column is a starter playbook. It should be replaced with approved, tested interventions and measured with a holdout experiment.

## License

MIT. See [LICENSE](LICENSE).
