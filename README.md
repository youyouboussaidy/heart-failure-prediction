# Heart Failure Prediction

Group project for the Introduction to Machine Learning course.
We predict if a patient with heart failure will die during the follow-up (DEATH_EVENT),
using the Heart Failure Clinical Records dataset from the UCI Machine Learning Repository.

## Group
Younes Boussaid, Noha Bourrich, Raphaël Brun, Romain Peloux

## Files
- heart_failure_clinical_records_dataset.csv : raw dataset
- 01_eda.py : data exploration (statistics and graphs)
- 02_preprocessing.py : data preparation (remove time, train/test split, scaling)
- data_processed/ : processed train and test data
- 03_knn.py : KNN model and tuning of k
- 04_decision_tree.py : Decision Tree model and tuning of max_depth
- 05_logistic_regression.py : Logistic Regression model and tuning of C
- 06_evaluation.py : comparison of the 3 models (precision, recall, F1, confusion matrices, ROC)
- main.py : runs the full analysis
- Heart Failure Prediction Report.pdf : final report

## How to run
pip install -r requirements.txt
python main.py

## Results
The best model is the Decision Tree (max_depth=2), with an F1-score of 0.514 on the test set.
The most important variables are serum_creatinine and ejection_fraction.
All the details are in the report.
