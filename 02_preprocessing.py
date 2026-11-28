import pandas as pd

data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

# no missing values in the dataset, so no imputation is needed
print(data.isnull().sum().sum())

# time is removed because we don't know it when the patient arrives (data leakage)
X = data.drop(columns=["DEATH_EVENT", "time"])
y = data["DEATH_EVENT"]

print(X.shape)
print(y.shape)
