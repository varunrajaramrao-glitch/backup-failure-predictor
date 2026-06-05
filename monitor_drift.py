import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

reference = pd.read_csv('backup_jobs.csv').head(500)
current = pd.read_csv('backup_jobs.csv').tail(500)

report = Report([DataDriftPreset()])
snapshot = report.run(reference_data=reference, current_data=current)
snapshot.save_html('drift_report.html')

print("Drift report saved.")