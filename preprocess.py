import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Load data
df = pd.read_csv('backup_jobs.csv')

# One hot encode job_name
df = pd.get_dummies(df, columns=['job_name'], drop_first=False)

print("Columns after encoding:")
print(df.columns.tolist())
print(f"\nShape after encoding: {df.shape}")
# Separate features and target
X = df.drop('job_failed', axis=1)
y = df['job_failed']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
print(f"\nTraining failure rate: {y_train.mean():.1%}")
print(f"Test failure rate: {y_test.mean():.1%}")
# Scale numerical features
scaler = StandardScaler()

numerical_cols = ['data_size_tb', 'avg_runtime_hrs', 'scheduled_hour_utc']

X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

print("\nAfter scaling - Training set numerical stats:")
print(X_train[numerical_cols].describe().round(2))

# Save processed data
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print("\nProcessed data saved.")


# Apply SMOTE to training data only
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"\nBefore SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE: {pd.Series(y_train_resampled).value_counts().to_dict()}")
# Save resampled training data
pd.DataFrame(X_train_resampled, columns=X_train.columns).to_csv('X_train_resampled.csv', index=False)
pd.Series(y_train_resampled, name='job_failed').to_csv('y_train_resampled.csv', index=False)

print("Resampled training data saved.")