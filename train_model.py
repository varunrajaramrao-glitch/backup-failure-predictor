import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load processed data
X_train = pd.read_csv('X_train_resampled.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train_resampled.csv').squeeze()
y_test = pd.read_csv('y_test.csv').squeeze()

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)
print("Model training complete.")
# Make predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Success', 'Failure']))
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Success', 'Predicted Failure'],
            yticklabels=['Actual Success', 'Actual Failure'])
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("\nConfusion Matrix:")
print(cm)
# Feature Importance
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))
import joblib

# Save model
joblib.dump(model, 'backup_failure_model.pkl')
print("\nModel saved as backup_failure_model.pkl")
