import joblib
import pandas as pd

# Load saved model
model = joblib.load('backup_failure_model.pkl')
print("Model loaded successfully.")
# Sample new backup job
new_job = pd.DataFrame([{
    'data_size_tb': 45.0,
    'prev_job_failed': 1,
    'scheduled_hour_utc': 2,
    'auto_aborted': 0,
    'avg_runtime_hrs': 5.5,
    'error_intermittent': 1,
    'recent_changes': 0,
    'config_changed': 0,
    'perf_params_ok': 0,
    'dsc_db_connected': 1,
    'storage_connected': 1,
    'version_issue': 0,
    'db_params_correct': 0,
    'systemctl_logs_ok': 1,
    'dbs_params_standard': 1,
    'somaxconn_standard': 1,
    'hung_barnc_processes': 1,
    'job_name_Archive_Backup': 0,
    'job_name_Critical_Objects_Backup': 1,
    'job_name_Full_Backup': 0,
    'job_name_Incremental_Backup': 0,
}])

# Make prediction
prediction = model.predict(new_job)
probability = model.predict_proba(new_job)

print(f"\nPrediction: {'FAILURE' if prediction[0] == 1 else 'SUCCESS'}")
print(f"Failure probability: {probability[0][1]:.1%}")
# Custom threshold for ops use case
threshold = 0.30
if probability[0][1] >= threshold:
    print(f"\n⚠️  ALERT: Failure probability {probability[0][1]:.1%} exceeds threshold {threshold:.0%}")
    print("Recommend: Investigate before running this job.")
else:
    print(f"\n✅ Job appears safe to run.")