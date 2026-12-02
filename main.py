# runs the full analysis
scripts = ["01_eda.py", "02_preprocessing.py", "03_knn.py", "04_decision_tree.py",
           "05_logistic_regression.py", "06_evaluation.py"]

for script in scripts:
    print("========", script, "========")
    exec(open(script).read())

