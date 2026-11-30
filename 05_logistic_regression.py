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

# tuning of C with cross-validation
# C controls the regularization: small C = strong regularization (simpler model)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

C_values = [0.01, 0.1, 1, 10, 100]
train_scores = []
cv_scores = []

for C in C_values:
    model = LogisticRegression(C=C)
    f1_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
    acc_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()
    model.fit(X_train, y_train)
    acc_train = accuracy_score(y_train, model.predict(X_train))
    train_scores.append(acc_train)
    cv_scores.append(acc_cv)
    print("C =", C, "| train acc:", round(acc_train, 3), "| cv acc:", round(acc_cv, 3), "| cv f1:", round(f1_cv, 3))

# C values written as labels so the 5 points are well spaced on the graph
C_labels = ["0.01", "0.1", "1", "10", "100"]
plt.plot(C_labels, train_scores, marker="o", label="train")
plt.plot(C_labels, cv_scores, marker="o", label="cross-validation")
plt.xlabel("C")
plt.ylabel("accuracy")
plt.title("Logistic Regression: train vs cross-validation accuracy")
plt.legend()
plt.show()

# C = 0.01 underfits (f1 almost 0, the model predicts almost only "no death")
# C = 10 has the best cv f1 and the gap stays small
best_log_reg = LogisticRegression(C=10)
best_log_reg.fit(X_train, y_train)

print("best C = 10")
print("train accuracy:", accuracy_score(y_train, best_log_reg.predict(X_train)))
print("test accuracy:", accuracy_score(y_test, best_log_reg.predict(X_test)))