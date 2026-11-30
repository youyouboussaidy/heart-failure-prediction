import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X_train = pd.read_csv("data_processed/X_train.csv")
X_test = pd.read_csv("data_processed/X_test.csv")
y_train = pd.read_csv("data_processed/y_train.csv")["DEATH_EVENT"]
y_test = pd.read_csv("data_processed/y_test.csv")["DEATH_EVENT"]

# first tree without any limit
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)

# train accuracy = 1.0 so the tree learns the train set by heart (overfitting)
print("train accuracy:", accuracy_score(y_train, tree.predict(X_train)))
print("test accuracy:", accuracy_score(y_test, tree.predict(X_test)))

# tuning of max_depth with cross-validation
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

depths = range(1, 11)
train_scores = []
cv_scores = []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    f1_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1").mean()
    acc_cv = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()
    model.fit(X_train, y_train)
    acc_train = accuracy_score(y_train, model.predict(X_train))
    train_scores.append(acc_train)
    cv_scores.append(acc_cv)
    print("max_depth =", d, "| train acc:", round(acc_train, 3), "| cv acc:", round(acc_cv, 3), "| cv f1:", round(f1_cv, 3))

plt.plot(depths, train_scores, marker="o", label="train")
plt.plot(depths, cv_scores, marker="o", label="cross-validation")
plt.xlabel("max_depth")
plt.ylabel("accuracy")
plt.title("Decision Tree: train vs cross-validation accuracy")
plt.legend()
plt.show()

# from max_depth = 3 the gap between train and cv is more than 10 points (overfitting)
# max_depth = 2 has the best cv f1 with a small gap
best_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
best_tree.fit(X_train, y_train)

print("best max_depth = 2")
print("train accuracy:", accuracy_score(y_train, best_tree.predict(X_train)))
print("test accuracy:", accuracy_score(y_test, best_tree.predict(X_test)))
