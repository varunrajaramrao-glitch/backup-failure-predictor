# Backup Failure Predictor

[![ML Pipeline](https://github.com/varunrajaramrao-glitch/backup-failure-predictor/actions/workflows/ml_pipeline.yml/badge.svg)](https://github.com/varunrajaramrao-glitch/backup-failure-predictor/actions/workflows/ml_pipeline.yml)


Production systems cannot wait for backup failures. Backup is one of the most important steps in data security and maintenance. So I built a prediction model that takes into account backup job parameters and predicts if a backup will fail in the next run. This helps backup admins be proactive and take necessary actions to prevent failures — rather than waking up at midnight to debug a critical backup failure.

## The ML Pipeline

```
Data Generation → Exploration → Preprocessing → Model Training → Evaluation → Prediction
```

## Problem Statement

- Backup job failures are costly — data loss, SLA breaches, midnight incidents
- Traditional monitoring is reactive — alerts fire after the failure happens
- This model is proactive — flags high-risk jobs before they run

## Dataset

Synthetic dataset of 1000 backup job records generated using real production domain knowledge from Teradata DSA environments.

**18 features including:**
- Job type and data size
- Previous job status
- System health indicators (BARNC processes, DBS params, Somaxconn values)
- Connectivity checks
- Configuration parameters

**Target variable:** `job_failed` (binary — 0: success, 1: failure)

## Tech Stack

- **Python** — core language
- **Scikit-learn** — Random Forest classifier
- **Imbalanced-learn** — SMOTE for handling class imbalance
- **Pandas / NumPy** — data processing
- **Matplotlib / Seaborn** — visualization

## Key ML Decisions

**Why Random Forest?**
Handles class imbalance better than single decision trees. Majority voting across 200 trees reduces overfitting on unseen backup jobs.

**Why SMOTE?**
Real backup failure rate is ~9% — heavily imbalanced. SMOTE generates synthetic failure records to balance training data without touching test data.

**Why a custom threshold?**
Raw model predictions are binary. In ops context — missing a real failure is far more costly than a false alarm. Custom threshold of 30% triggers alerts for investigation even when model predicts success.

## Results

| Metric | Value |
|--------|-------|
| Overall Accuracy | 78% |
| Failure Recall | 17% |
| Alert Threshold | 30% |

*Note: Low recall is expected with 1000 synthetic records. Real production data with years of failure history would significantly improve recall.*

## Screenshots

### Failure Rate by Job Type
![Failure Rate](failure_by_job.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Generate synthetic dataset
python generate_data.py

# Explore the data
python explore_data.py

# Preprocess and apply SMOTE
python preprocess.py

# Train the model
python train_model.py

# Make a prediction
python predict.py
```

## Future Enhancements

- Integrate with real Teradata DSA job logs via API
- Add MLflow for experiment tracking
- Deploy prediction API using FastAPI and Docker
- Set up automated retraining pipeline
- Add Slack/email alerts for high-risk jobs

## Author

Varun Rajaram Rao — Senior Cloud Administrator transitioning to MLOps/AI Engineering

[LinkedIn](https://www.linkedin.com/in/varun-rajaram-rao-5b71071a0) | [GitHub](https://github.com/varunrajaramrao-glitch)
