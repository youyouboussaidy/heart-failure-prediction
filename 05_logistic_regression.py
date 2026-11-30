import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X_train = pd.read_csv("data_processed/X_train.csv")
X_test = pd.read_csv("data_processed/X_test.csv")
y_train = pd.read_csv("data_processed/y_train.csv")["DEATH_EVENT"]
y_test = pd.read_csv("data_processed/y_test.csv")["DEATH_EVENT"]

log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)

print("train accuracy:", accuracy_score(y_train, log_reg.predict(X_train)))
print("test accuracy:", accuracy_score(y_test, log_reg.predict(X_test)))

# coefficients: positive = more risk of death, negative = less risk
coefs = pd.DataFrame({"feature": X_train.columns, "coefficient": log_reg.coef_[0]})
print(coefs)