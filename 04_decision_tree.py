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
