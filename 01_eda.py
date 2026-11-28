import pandas as pd

# load the data
data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print(data.head())
print(data.shape)
print(data.info())

# missing values and duplicates
print(data.isnull().sum())
print(data.duplicated().sum())

# summary statistics
numerical = ["age", "creatinine_phosphokinase", "ejection_fraction", "platelets",
             "serum_creatinine", "serum_sodium", "time"]

print(data[numerical].describe())
print(data[numerical].median())