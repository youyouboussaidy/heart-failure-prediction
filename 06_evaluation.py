import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score

X_train = pd.read_csv("data_processed/X_train.csv")
X_test = pd.read_csv("data_processed/X_test.csv")
y_train = pd.read_csv("data_processed/y_train.csv")["DEATH_EVENT"]
y_test = pd.read_csv("data_processed/y_test.csv")["DEATH_EVENT"]

# the 3 models with the best values found in 03, 04 and 05
models = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree (max_depth=2)": DecisionTreeClassifier(max_depth=2, random_state=42),
    "Logistic Regression (C=10)": LogisticRegression(C=10),
}

for name in models:
    models[name].fit(X_train, y_train)

# precision, recall and f1-score on the test set
for name in models:
    y_pred = models[name].predict(X_test)
    print(name)
    print("precision:", round(precision_score(y_test, y_pred), 3))
    print("recall:", round(recall_score(y_test, y_pred), 3))
    print("f1-score:", round(f1_score(y_test, y_pred), 3))