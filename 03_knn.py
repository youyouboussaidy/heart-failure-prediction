import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X_train = pd.read_csv("data_processed/X_train.csv")
X_test = pd.read_csv("data_processed/X_test.csv")
y_train = pd.read_csv("data_processed/y_train.csv")["DEATH_EVENT"]
y_test = pd.read_csv("data_processed/y_test.csv")["DEATH_EVENT"]

# first KNN with the default value k = 5
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)

print("train accuracy:", accuracy_score(y_train, knn.predict(X_train)))
print("test accuracy:", accuracy_score(y_test, knn.predict(X_test)))

# tuning of k with cross-validation
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt

# stratified because the classes are not balanced
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

k_values = range(1, 22, 2)
train_scores = []
cv_scores = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    # f1 is better than accuracy here because there are less deaths than survivals
    f1_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
    acc_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()
    model.fit(X_train, y_train)
    acc_train = accuracy_score(y_train, model.predict(X_train))
    train_scores.append(acc_train)
    cv_scores.append(acc_cv)
    print("k =", k, "| train acc:", round(acc_train, 3), "| cv acc:", round(acc_cv, 3), "| cv f1:", round(f1_cv, 3))

plt.plot(k_values, train_scores, marker="o", label="train")
plt.plot(k_values, cv_scores, marker="o", label="cross-validation")
plt.xlabel("k")
plt.ylabel("accuracy")
plt.title("KNN: train vs cross-validation accuracy")
plt.legend()
plt.show()

# k = 1 and k = 3 overfit (gap > 10 points between train and cv)
# k = 5 has the best cv f1 with a small gap, so we keep k = 5
best_knn = KNeighborsClassifier(n_neighbors=5)
best_knn.fit(X_train, y_train)

print("best k = 5")
print("train accuracy:", accuracy_score(y_train, best_knn.predict(X_train)))
print("test accuracy:", accuracy_score(y_test, best_knn.predict(X_test)))
