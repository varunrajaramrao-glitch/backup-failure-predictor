import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

n_samples = 1000

# Generate features
data = {
    'job_name': np.random.choice(['Full_Backup', 'Incremental_Backup', 'Archive_Backup', 'Critical_Objects_Backup'], n_samples),
    'data_size_tb': np.round(np.random.uniform(0.5, 50.0, n_samples), 2),
    'prev_job_failed': np.random.choice([0, 1], n_samples, p=[0.90, 0.10]),
    'scheduled_hour_utc': np.random.choice(range(24), n_samples),
    'auto_aborted': np.random.choice([0, 1], n_samples, p=[0.92, 0.08]),
    'avg_runtime_hrs': np.round(np.random.uniform(0.5, 6.0, n_samples), 2),
    'error_intermittent': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
    'recent_changes': np.random.choice([0, 1], n_samples, p=[0.90, 0.10]),
    'config_changed': np.random.choice([0, 1], n_samples, p=[0.92, 0.08]),
    'perf_params_ok': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
    'dsc_db_connected': np.random.choice([0, 1], n_samples, p=[0.93, 0.07]),
    'storage_connected': np.random.choice([0, 1], n_samples, p=[0.94, 0.06]),
    'version_issue': np.random.choice([0, 1], n_samples, p=[0.93, 0.07]),
    'db_params_correct': np.random.choice([0, 1], n_samples, p=[0.88, 0.12]),
    'systemctl_logs_ok': np.random.choice([0, 1], n_samples, p=[0.87, 0.13]),
    'dbs_params_standard': np.random.choice([0, 1], n_samples, p=[0.88, 0.12]),
    'somaxconn_standard': np.random.choice([0, 1], n_samples, p=[0.89, 0.11]),
    'hung_barnc_processes': np.random.choice([0, 1], n_samples, p=[0.91, 0.09]),
}
df = pd.DataFrame(data)

# Generate target variable based on real failure patterns
failure_probability = (
    0.03 +  # base failure rate
    0.25 * df['hung_barnc_processes'] +
    0.20 * df['dbs_params_standard'] +
    0.20 * df['somaxconn_standard'] +
    0.15 * df['systemctl_logs_ok'] +
    0.10 * df['prev_job_failed'] +
    0.10 * (df['data_size_tb'] > 30).astype(int)
)

# Cap probability at 1.0
failure_probability = failure_probability.clip(0, 1)

# Generate job_failed based on probability
df['job_failed'] = (np.random.random(n_samples) < failure_probability).astype(int)

# Save to CSV
df.to_csv('backup_jobs.csv', index=False)

print(f"Dataset generated: {len(df)} records")
print(f"Failure rate: {df['job_failed'].mean():.1%}")
print(df['job_failed'].value_counts())