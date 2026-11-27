# Heart Failure Prediction

Final assignment for the Introduction to Machine Learning course.

## Group

- Noha Bourrich
- Younes Boussaid
- Raphaël Brun
- Romain Peloux

## Dataset

Heart Failure Clinical Records, from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records

299 patients, 13 columns. The target is `DEATH_EVENT` (0 = no death, 1 = death during follow-up).

## Files

- `heart_failure_clinical_records_dataset.csv`: raw dataset
- `01_eda.py`: data exploration (statistics, missing values, outliers, plots)

## How to run

```
pip install -r requirements.txt
python 01_eda.py
```
