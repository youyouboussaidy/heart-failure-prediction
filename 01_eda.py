import pandas as pd

# load the data
data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print(data.head())
print(data.shape)
print(data.info())

# missing values
print(data.isnull().sum())

# summary statistics
numerical = ["age", "creatinine_phosphokinase", "ejection_fraction", "platelets",
             "serum_creatinine", "serum_sodium", "time"]

print(data[["age", "creatinine_phosphokinase", "ejection_fraction"]].describe())
print(data[["platelets", "serum_creatinine", "serum_sodium", "time"]].describe())

# target distribution
import matplotlib.pyplot as plt
import seaborn as sns

deaths = data["DEATH_EVENT"].sum()
survivors = len(data) - deaths
print("no death:", survivors, "| death:", deaths)

plt.bar(["no death", "death"], [survivors, deaths])
plt.title("Number of patients by DEATH_EVENT")
plt.show()

# distribution of the numerical features
data[numerical].hist(figsize=(12, 8), bins=20)
plt.show()

# correlation between the features
plt.figure(figsize=(12, 9))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation matrix")
plt.show()


print(data.groupby("DEATH_EVENT")[["age", "creatinine_phosphokinase", "ejection_fraction"]].mean())
print(data.groupby("DEATH_EVENT")[["platelets", "serum_creatinine", "serum_sodium", "time"]].mean())