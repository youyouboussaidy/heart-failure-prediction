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

# target distribution
import matplotlib.pyplot as plt
import seaborn as sns

print(data["DEATH_EVENT"].value_counts())

sns.countplot(x="DEATH_EVENT", data=data)
plt.title("Number of patients by DEATH_EVENT")
plt.show()

# distribution of the numerical features
data[numerical].hist(figsize=(12, 8), bins=20)
plt.tight_layout()
plt.show()

# outliers
plt.figure(figsize=(12, 8))
for i in range(len(numerical)):
    plt.subplot(3, 3, i + 1)
    sns.boxplot(y=data[numerical[i]])
plt.tight_layout()
plt.show()

# correlation between the features
plt.figure(figsize=(12, 9))
sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation matrix")
plt.show()

print(data.groupby("DEATH_EVENT")[numerical].mean())