import pandas as pd

data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

# no missing values in the dataset, so no imputation is needed
print(data.isnull().sum().sum())

# time is removed because we don't know it when the patient arrives (data leakage)
X = data.drop(columns=["DEATH_EVENT", "time"])
y = data["DEATH_EVENT"]

print(X.shape)
print(y.shape)



# split train / test
from sklearn.model_selection import train_test_split

# stratify keeps the same % of deaths in train and test (the classes are not balanced)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(X_train.shape, X_test.shape)
print(y_train.value_counts())
print(y_test.value_counts())


# scaling
from sklearn.preprocessing import StandardScaler

# binary columns (anaemia, diabetes, ...) are already 0/1 so no one-hot encoding is needed
numerical = ["age", "creatinine_phosphokinase", "ejection_fraction", "platelets",
             "serum_creatinine", "serum_sodium"]

scaler = StandardScaler()
# fit only on the train set so the test set stays unseen
X_train[numerical] = scaler.fit_transform(X_train[numerical])
X_test[numerical] = scaler.transform(X_test[numerical])

print(X_train.head())


# save the processed data
import os

os.makedirs("data_processed", exist_ok=True)

X_train.to_csv("data_processed/X_train.csv", index=False)
X_test.to_csv("data_processed/X_test.csv", index=False)
y_train.to_csv("data_processed/y_train.csv", index=False)
y_test.to_csv("data_processed/y_test.csv", index=False)

print("processed data saved")