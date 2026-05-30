import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('backup_jobs.csv')

# Basic info
print("Shape:", df.shape)
print("\nColumn types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
# Check target variable distribution
print("\nTarget variable distribution:")
print(df['job_failed'].value_counts())
print(f"\nFailure rate: {df['job_failed'].mean():.1%}")

# Check basic statistics
print("\nNumerical columns summary:")
print(df[['data_size_tb', 'avg_runtime_hrs', 'scheduled_hour_utc']].describe())

# Visualize failure rate by job type
failure_by_job = df.groupby('job_name')['job_failed'].mean() * 100
plt.figure(figsize=(10, 5))
failure_by_job.plot(kind='bar', color='steelblue')
plt.title('Failure Rate by Job Type')
plt.xlabel('Job Name')
plt.ylabel('Failure Rate (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('failure_by_job.png')
plt.show()
print(failure_by_job)