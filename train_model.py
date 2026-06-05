import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, recall_score)

# Load processed data
X_train = pd.read_csv('X_train_resampled.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train_resampled.csv').squeeze()
y_test = pd.read_csv('y_test.csv').squeeze()

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# MLflow experiment tracking
mlflow.set_experiment("backup-failure-predictor")

with mlflow.start_run():

    # Define model parameters
    n_estimators = 100
    max_depth = 10
    min_samples_leaf = 2

    # Log parameters
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("min_samples_leaf", min_samples_leaf)

    # Train model
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Model training complete.")

    # Predictions
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("recall", recall)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Success', 'Failure']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Success', 'Predicted Failure'],
                yticklabels=['Actual Success', 'Actual Failure'])
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("\nConfusion Matrix:")
    print(cm)

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))

    # Save model
    joblib.dump(model, 'backup_failure_model.pkl')
    print("\nModel saved as backup_failure_model.pkl")

    # Log model and artifacts
    mlflow.sklearn.log_model(model, "model")
    mlflow.log_artifact("confusion_matrix.png")

    print(f"\nAccuracy: {accuracy:.2f}")
    print(f"Recall: {recall:.2f}")
    print("MLflow tracking complete.")