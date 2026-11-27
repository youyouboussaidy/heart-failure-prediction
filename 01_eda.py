import pandas as pd

# load the data
data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print(data.head())
print(data.shape)
print(data.info())