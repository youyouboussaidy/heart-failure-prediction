import pandas as pd

# load the data
data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print(data.head())
print(data.shape)
print(data.info())

# missing values and duplicates
print(data.isnull().sum())
print(data.duplicated().sum())