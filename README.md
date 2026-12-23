# Diabetes Disease Progression Prediction

A complete machine-learning project that predicts **how much a diabetes patient's disease will have
progressed one year after the first check-up**, using 10 measurements taken at that first visit
(age, sex, BMI, blood pressure and six blood tests).

* **Type:** regression (the answer is a number, not a category)
* **Data:** 442 diabetes patients, 10 baseline features, 1 target (`progression`, range 25 to 346)
* **Models compared:** Linear Regression, Ridge Regression, Random Forest, Gradient Boosting
* **Final model:** tuned Ridge Regression, **R2 = 0.446**, typical error about 54 points
  (a model that always guesses the average is off by about 73)

> Educational project only. It is not a medical device and must not be used for real medical decisions.

## Project structure

```
Diabetes_Progression_Prediction/
|-- diabetes_progression_prediction.py      <- the whole project as one script (Steps 1-10)
|-- Diabetes_Progression_Prediction.ipynb   <- the same project as a notebook, with outputs and charts
|-- requirements.txt
|-- data/
|   `-- Diabetes_Dataset.csv                <- 442 rows (rebuilt automatically if you delete it)
|-- output/                                 <- 14 charts (created by the script)
`-- models/                                 <- saved model, feature list, results.json
```

## How to run

You need Python 3.9 or newer. Open a terminal **inside this folder** and run:

```bash
pip install -r requirements.txt
python diabetes_progression_prediction.py
```

It takes roughly 20-60 seconds (depending on your computer), needs **no internet connection**, and creates the
`output/` and `models/` folders by itself. To use the notebook instead: `pip install jupyter`, then
`jupyter notebook` and open `Diabetes_Progression_Prediction.ipynb` (start Jupyter from this folder so the paths work).

## What the script does

| Step | What happens |
|------|--------------|
| 1 | Load the CSV, look at shape, types, statistics, missing values and the target column |
| 2 | Exploratory data analysis: 10 charts (`output/1_...` to `output/10_...`) |
| 3 | Preprocessing: drop the ID column, check missing values and duplicates, report outliers, encode `sex`, create 3 new features (`ldl_hdl_ratio`, `bmi_x_bp`, `is_obese`) |
| 4 | 80/20 train-test split (13 features in total) |
| 5 | Train 4 models with a `StandardScaler` inside a `Pipeline`, compare them with a "always guess the average" baseline, R2, RMSE, MAE and 5-fold cross-validation |
| 6 | Comparison charts: performance, actual vs predicted, residual plots, feature importance (`11_...` to `14_...`) |
| 7 | Pick the best model **by cross-validation** and tune it with `GridSearchCV` |
| 8 | Save the model, feature names and a `model_results.json` summary |
| 9 | Load the saved files again and predict for 5 test patients plus one hand-typed example patient |
| 10 | Print a summary report |

## Results

Test set = 89 patients the models never saw during training. Numbers come from one run with
`random_state=42`; other library versions may differ slightly.

| Model | Test R2 | Test RMSE | Test MAE | CV R2 |
|-------|--------:|----------:|---------:|------:|
| Baseline (always the average) | -0.012 | 73.22 | 64.01 | - |
| Linear Regression | 0.4515 | 53.91 | 42.73 | 0.4881 |
| Ridge Regression | 0.4462 | 54.17 | 43.13 | 0.4908 |
| Random Forest | 0.4392 | 54.51 | 44.24 | 0.4204 |
| Gradient Boosting | 0.4379 | 54.57 | 43.92 | 0.3514 |
| **Ridge Regression (tuned)** | **0.4462** | **54.17** | **43.13** | - |

Tuning kept `alpha = 1`, so the tuned model is the same as the untuned one. That is a normal outcome:
tuning only helps when the default settings are not already close to the best ones.

## Key findings

* **BMI** (correlation 0.59) and **ltg** (a triglyceride-related blood test, 0.57) are the strongest signals,
  followed by blood pressure (0.44). HDL ("good" cholesterol) is the only strong negative one (-0.40).
* Average progression is about 109 for patients with a normal BMI, 165 if overweight, and 213 if obese.
* The models explain only a bit under half of the variation (R2 around 0.45). That is expected with
  10 simple baseline measurements and 442 patients, and it is also what this well-known dataset usually gives.
* Simple linear models did as well as Random Forest and Gradient Boosting (and better in cross-validation),
  which is common on small datasets.
* Residual plots show no clear curve, so the models are not systematically wrong; the rest is simply
  variation the available features cannot explain.

## Understand it in 2 minutes

* **Regression** - predicting a number (here: disease progression).
* **Baseline** - the dumbest possible model (always guess the average). A real model must beat it.
* **R2** - share of the ups and downs in the target that the model explains (1.0 is perfect, 0 is no better than the average).
* **RMSE** - the typical size of a mistake, in the same units as the target (bigger mistakes count more).
* **MAE** - the average size of a mistake, in the same units as the target.
* **Residual** - actual value minus predicted value.
* **Feature engineering** - building new columns from existing ones (here: cholesterol ratio, BMI times blood pressure, obese yes/no).
* **Pipeline** - the scaler and the model chained together, so the scaler only ever learns from training data (no data leakage).
* **Ridge Regression** - linear regression with a penalty that keeps coefficients small; it copes better when features overlap, like total cholesterol and LDL.
* **Cross-validation** and **GridSearchCV** - repeated validation on slices of the training data, and automatic search for the best model settings.

## Data source

Diabetes dataset from Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression" (Annals of Statistics, 2004),
distributed with scikit-learn (`sklearn.datasets.load_diabetes(scaled=False)`, original measurement units).
Columns were renamed (`s1`..`s6` -> `tc`, `ldl`, `hdl`, `tch`, `ltg`, `glu`; `target` -> `progression`), and
`patient_id` is only a row number added for this project. `sex` is coded 1 and 2 in the data; scikit-learn's documentation does not say which code is male or female, so the charts label them "Sex code 1" and "Sex code 2".

If scikit-learn shows a version warning when loading the `.pkl` files, simply re-run the script: it recreates them.
