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
