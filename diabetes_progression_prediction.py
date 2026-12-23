"""
Diabetes Disease Progression Prediction Project

Goal    : Predict how much a diabetes patient's disease will have progressed one year after
          the first check-up, using 10 baseline measurements (age, sex, BMI, blood pressure
          and six blood serum tests).
Dataset : 442 diabetes patients (Efron, Hastie, Johnstone, Tibshirani - 2004), included in scikit-learn
Type    : Regression (predicting a number, not a category)

How to run:   python diabetes_progression_prediction.py
"""

# %% [markdown]
# # Diabetes Disease Progression Prediction Project
#
# **Goal:** predict a number that measures how much a diabetes patient's disease has **progressed
# one year after the baseline check-up**, using measurements taken at the baseline visit.
#
# **Dataset:** 442 diabetes patients, 10 baseline features (age, sex, BMI, blood pressure, 6 blood tests).
#
# **Type:** Regression - the target is a number (a higher value means more progression).
#
# > This is a learning project. It is **not** a medical tool.

# %% [markdown]
# ## Import Required Libraries

# %%
import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# Show full tables in the printed output (instead of hiding columns with "...")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)

# %% [markdown]
# ## Set Up Directories
#
# The script creates `data/`, `output/` and `models/` next to itself if they do not exist.

# %%
# BASE_DIR = the folder where this file lives (works for a .py script AND for a Jupyter notebook)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # running as a .py script
except NameError:
    BASE_DIR = os.getcwd()                                  # running inside Jupyter Notebook

DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Create directories if they don't exist
for directory in [DATA_DIR, OUTPUT_DIR, MODEL_DIR]:
    os.makedirs(directory, exist_ok=True)

# Are we running inside Jupyter? (then we also display each chart under its cell)
IN_NOTEBOOK = 'ipykernel' in sys.modules


def rel(path):
    """Show a short path (relative to the project folder) in the printed messages."""
    return os.path.relpath(path, BASE_DIR)


def save_figure(filename):
    """Save the current chart into the output folder (and show it when inside Jupyter)."""
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches='tight')
    if IN_NOTEBOOK:
        plt.show()
    plt.close()


print("=" * 60)
print("DIABETES DISEASE PROGRESSION PREDICTION PROJECT")
print("=" * 60)

# %% [markdown]
# ## Step 1: Load and Explore the Data

# %%
print("STEP 1: LOADING AND EXPLORING THE DATA")

DATA_FILE = os.path.join(DATA_DIR, 'Diabetes_Dataset.csv')


def create_dataset_from_sklearn(path):
    """If the CSV is missing, rebuild it from the copy of the dataset that ships with
    scikit-learn. No internet connection is needed."""
    from sklearn.datasets import load_diabetes
    raw = load_diabetes(as_frame=True, scaled=False)      # scaled=False -> original measurement units
    data = raw.frame.copy()
    data = data.rename(columns={
        's1': 'tc',     # total serum cholesterol
        's2': 'ldl',    # low-density lipoproteins ("bad" cholesterol)
        's3': 'hdl',    # high-density lipoproteins ("good" cholesterol)
        's4': 'tch',    # total cholesterol / HDL
        's5': 'ltg',    # possibly log of serum triglycerides level
        's6': 'glu',    # blood sugar level
        'target': 'progression'
    })
    data['age'] = data['age'].astype(int)
    data['sex'] = data['sex'].astype(int)
    data.insert(0, 'patient_id', np.arange(1, len(data) + 1))   # simple row number
    data.to_csv(path, index=False)
    print(f"Dataset file was missing - rebuilt it at: {rel(path)}")


if not os.path.exists(DATA_FILE):
    create_dataset_from_sklearn(DATA_FILE)

# Load the dataset
df = pd.read_csv(DATA_FILE)
print(f"Dataset loaded successfully! Shape: {df.shape}")

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Data overview
print("\n" + "-" * 40)
print("DATASET INFORMATION:")
print("-" * 40)
print(df.info())

print("\n" + "-" * 40)
print("STATISTICAL SUMMARY:")
print("-" * 40)
print(df.describe().T)

# Check for missing values
print("\n" + "-" * 40)
print("MISSING VALUES:")
print("-" * 40)
missing_values = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_values,
    'Missing %': missing_percent
})
if missing_df['Missing Count'].sum() == 0:
    print("No missing values found in this dataset.")
else:
    print(missing_df[missing_df['Missing Count'] > 0])

# Look at the target column (what we want to predict)
print("\n" + "-" * 40)
print("TARGET COLUMN (progression):")
print("-" * 40)
print(f"Lowest value : {df['progression'].min():.0f}")
print(f"Highest value: {df['progression'].max():.0f}")
print(f"Average      : {df['progression'].mean():.1f}")
print(f"Median       : {df['progression'].median():.1f}")
print(f"Std. dev.    : {df['progression'].std():.1f}")

# %% [markdown]
# ## Step 2: Exploratory Data Analysis and Visualizations
#
# All charts are saved in the `output/` folder.

# %%
print("STEP 2: EXPLORATORY DATA ANALYSIS")

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("viridis")

# The 10 original measurement columns and the target
feature_cols = ['age', 'sex', 'bmi', 'bp', 'tc', 'ldl', 'hdl', 'tch', 'ltg', 'glu']
target_col = 'progression'

# Extra columns that are used ONLY for drawing charts (they are removed again in Step 3)
df['SexGroup'] = df['sex'].map({1: 'Sex code 1', 2: 'Sex code 2'})
df['BMICategory'] = pd.cut(df['bmi'], bins=[0, 18.5, 25, 30, 100], right=False,
                           labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
df['AgeGroup'] = pd.cut(df['age'], bins=[0, 30, 40, 50, 60, 120], right=False,
                        labels=['Under 30', '30-39', '40-49', '50-59', '60+'])

# 2.1 Progression Distribution
plt.figure(figsize=(12, 6))
sns.histplot(df['progression'], kde=True, bins=30, color='steelblue')
plt.axvline(df['progression'].mean(), color='#ff6b6b', linestyle='--', linewidth=2,
            label=f"Mean = {df['progression'].mean():.1f}")
plt.axvline(df['progression'].median(), color='#51cf66', linestyle='--', linewidth=2,
            label=f"Median = {df['progression'].median():.1f}")
plt.title('Distribution of Disease Progression', fontsize=16, fontweight='bold')
plt.xlabel('Disease Progression (1 year after baseline)')
plt.ylabel('Number of Patients')
plt.legend()
save_figure('1_progression_distribution.png')

# %% [markdown]
# Figure 1 - progression ranges from 25 to 346 with an average of about 152. The distribution leans slightly to
# the right: a few patients have very high progression.

# %%
# 2.2 Age vs Progression
plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='age', y='progression',
            scatter_kws={'alpha': 0.5, 's': 40, 'color': '#4dabf7'},
            line_kws={'color': '#ff6b6b', 'linewidth': 2})
plt.title('Age vs Disease Progression', fontsize=16, fontweight='bold')
plt.xlabel('Age (years)')
plt.ylabel('Disease Progression')
save_figure('2_age_vs_progression.png')

# %% [markdown]
# Figure 2 - older patients tend to have slightly higher progression, but the trend is weak
# (correlation about 0.19) and the points are widely scattered.

# %%
# 2.3 BMI vs Progression
plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='bmi', y='progression',
            scatter_kws={'alpha': 0.5, 's': 40, 'color': '#51cf66'},
            line_kws={'color': '#ff6b6b', 'linewidth': 2})
plt.title('Body Mass Index (BMI) vs Disease Progression', fontsize=16, fontweight='bold')
plt.xlabel('BMI')
plt.ylabel('Disease Progression')
save_figure('3_bmi_vs_progression.png')

# %% [markdown]
# Figure 3 - BMI has the strongest link with progression (correlation about 0.59):
# the higher the BMI, the higher the progression.

# %%
# 2.4 Blood Pressure vs Progression
plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='bp', y='progression',
            scatter_kws={'alpha': 0.5, 's': 40, 'color': '#fcc419'},
            line_kws={'color': '#ff6b6b', 'linewidth': 2})
plt.title('Average Blood Pressure vs Disease Progression', fontsize=16, fontweight='bold')
plt.xlabel('Average Blood Pressure')
plt.ylabel('Disease Progression')
save_figure('4_bloodpressure_vs_progression.png')

# %% [markdown]
# Figure 4 - higher blood pressure goes with higher progression (correlation about 0.44).

# %%
# 2.5 Progression by Sex (Box Plot)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='SexGroup', y='progression', hue='SexGroup',
            order=['Sex code 1', 'Sex code 2'], hue_order=['Sex code 1', 'Sex code 2'],
            palette=['#4dabf7', '#ff6b6b'], legend=False)
plt.title('Disease Progression by Sex', fontsize=16, fontweight='bold')
plt.xlabel('Sex (coded 1 and 2 in the original data)')
plt.ylabel('Disease Progression')
save_figure('5_progression_by_sex.png')

# %% [markdown]
# Figure 5 - the two sex groups have almost the same progression (medians 140 and 141),
# so sex alone tells us very little.

# %%
# 2.6 Correlation Heatmap
plt.figure(figsize=(12, 10))
numeric_cols = feature_cols + [target_col]
corr_matrix = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            square=True, linewidths=0.5, mask=mask)
plt.title('Correlation Heatmap of Numerical Features', fontsize=16, fontweight='bold')
save_figure('6_correlation_heatmap.png')

# %% [markdown]
# Figure 6 - total cholesterol (tc) and LDL are strongly correlated (0.90), and hdl moves against tch (-0.74).
# Features that duplicate each other can confuse plain Linear Regression; Ridge Regression is built to cope with this.

# %%
# 2.7 Correlation of every feature with Progression
corr_with_target = df[feature_cols].corrwith(df[target_col]).sort_values()

plt.figure(figsize=(12, 7))
bar_colors = ['#51cf66' if v > 0 else '#ff6b6b' for v in corr_with_target.values]
plt.barh(corr_with_target.index, corr_with_target.values, color=bar_colors)
plt.axvline(0, color='black', linewidth=1)
plt.xlabel('Correlation with Disease Progression', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('How Each Feature Relates to Progression', fontsize=16, fontweight='bold')
for i, v in enumerate(corr_with_target.values):
    plt.text(v + (0.01 if v > 0 else -0.01), i, f'{v:.2f}', va='center',
             ha='left' if v > 0 else 'right')
plt.xlim(corr_with_target.min() - 0.1, corr_with_target.max() + 0.1)
save_figure('7_feature_correlation_with_progression.png')

# %% [markdown]
# Figure 7 - BMI (0.59) and ltg (0.57, a triglyceride-related blood test) are the strongest signals.
# HDL ("good" cholesterol) is the only strong negative one (-0.40): higher HDL goes with lower progression.

# %%
# 2.8 BMI Category vs Progression (for visualization only)
bmi_summary = df.groupby('BMICategory', observed=True)['progression'].agg(['mean', 'count'])
plt.figure(figsize=(12, 6))
plt.bar(range(len(bmi_summary)), bmi_summary['mean'], color='steelblue')
plt.xticks(range(len(bmi_summary)),
           [f"{name}\n(n={int(n)})" for name, n in zip(bmi_summary.index, bmi_summary['count'])])
plt.title('Average Progression by BMI Category', fontsize=16, fontweight='bold')
plt.xlabel('BMI Category')
plt.ylabel('Average Disease Progression')
for i, v in enumerate(bmi_summary['mean']):
    plt.text(i, v + 2, f'{v:.1f}', ha='center', fontweight='bold')
plt.ylim(0, bmi_summary['mean'].max() * 1.15)
save_figure('8_progression_by_bmi_category.png')

# %% [markdown]
# Figure 8 - average progression rises from about 109 (normal BMI) to 165 (overweight) and 213 (obese).
# The Underweight group has only 2 patients, so that bar should not be trusted.

# %%
# 2.9 Age Group vs Progression (for visualization only)
age_summary = df.groupby('AgeGroup', observed=True)['progression'].agg(['mean', 'count'])
plt.figure(figsize=(12, 6))
plt.bar(range(len(age_summary)), age_summary['mean'], color='steelblue')
plt.xticks(range(len(age_summary)),
           [f"{name}\n(n={int(n)})" for name, n in zip(age_summary.index, age_summary['count'])])
plt.title('Average Progression by Age Group', fontsize=16, fontweight='bold')
plt.xlabel('Age Group')
plt.ylabel('Average Disease Progression')
for i, v in enumerate(age_summary['mean']):
    plt.text(i, v + 2, f'{v:.1f}', ha='center', fontweight='bold')
plt.ylim(0, age_summary['mean'].max() * 1.15)
save_figure('9_progression_by_age_group.png')

# %% [markdown]
# Figure 9 - progression rises with age: about 127 for patients under 30, and about 170 for patients aged 60 or more.

# %%
# 2.10 Distribution of every feature (grid of histograms)
fig, axes = plt.subplots(2, 5, figsize=(22, 8))
axes = axes.ravel()
for i, col in enumerate(feature_cols):
    sns.histplot(df[col], kde=(col != 'sex'), bins=25, ax=axes[i], color='steelblue')
    axes[i].set_title(col, fontsize=11, fontweight='bold')
    axes[i].set_xlabel('')
plt.suptitle('Distribution of the Input Features', fontsize=18, fontweight='bold')
plt.tight_layout()
save_figure('10_feature_distributions_grid.png')

print("All EDA visualizations saved to output directory!")

# %% [markdown]
# Figure 10 - most features are roughly bell-shaped; hdl, tch and bmi lean a little to the right
# (a tail of high values). sex has only two possible values.

# %% [markdown]
# ## Step 3: Data Preprocessing

# %%
print("STEP 3: DATA PREPROCESSING")

# Keep ONLY the 10 real measurements and the target.
# This automatically drops: patient_id (just a row number) and the chart-only columns
# (SexGroup, BMICategory, AgeGroup).
df_processed = df[feature_cols + [target_col]].copy()
print(f"Columns kept: {df_processed.columns.tolist()}")

# Handle missing values (this dataset has none, but the code is ready for it)
print("\nHandling missing values...")
for col in feature_cols:
    if df_processed[col].isnull().any():
        median_value = df_processed[col].median()
        df_processed[col] = df_processed[col].fillna(median_value)
        print(f"{col}: missing values filled with median {median_value:.3f}")
print(f"Remaining missing values after imputation: {df_processed.isnull().sum().sum()}")

# Remove duplicate rows
duplicates = df_processed.duplicated().sum()
df_processed = df_processed.drop_duplicates()
print(f"Duplicate rows removed: {duplicates}")

# Look for outliers with the IQR rule (we only REPORT them - extreme values can be real patients)
Q1 = df_processed[feature_cols].quantile(0.25)
Q3 = df_processed[feature_cols].quantile(0.75)
IQR = Q3 - Q1
is_outlier = (df_processed[feature_cols] < Q1 - 1.5 * IQR) | (df_processed[feature_cols] > Q3 + 1.5 * IQR)
print("\nFeatures with the most outliers (kept in the data):")
print(is_outlier.sum().sort_values(ascending=False).head(5))


def prepare_features(data):
    """Turn raw patient measurements into the exact columns the model expects.
    The SAME function is used for the training data and for any new patient later (Step 9)."""
    data = data.copy()

    # Encode sex: the original codes 1 and 2 become 0 and 1
    data['sex'] = data['sex'].map({1: 0, 2: 1})

    # Create additional features
    data['ldl_hdl_ratio'] = data['ldl'] / data['hdl']          # "bad" vs "good" cholesterol
    data['bmi_x_bp'] = data['bmi'] * data['bp']                # body weight and blood pressure together
    data['is_obese'] = (data['bmi'] >= 30).astype(int)         # 1 if BMI is 30 or more
    return data


print("\nEncoding sex and creating additional features...")
df_processed = prepare_features(df_processed)
print("Additional features created:")
print(df_processed[['ldl_hdl_ratio', 'bmi_x_bp', 'is_obese']].head())

# Final check for NaN values
print("\n" + "-" * 40)
print("FINAL DATA CHECK:")
print("-" * 40)
print(f"Total NaN values in processed data: {df_processed.isnull().sum().sum()}")
print(f"Data types:\n{df_processed.dtypes}")

# %% [markdown]
# ## Step 4: Split Data into Features and Target

# %%
print("STEP 4: SPLITTING DATA FOR MODELING")

# Separate features and target
X = df_processed.drop(columns=[target_col])
y = df_processed[target_col]

# Safety check: the answer column must never be inside the features
assert target_col not in X.columns, "Target leaked into X!"

feature_names = X.columns.tolist()
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nFeatures ({len(feature_names)}): {feature_names}")

# Split the data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Average progression - training set: {y_train.mean():.1f} | test set: {y_test.mean():.1f}")

# Scaling note: Linear/Ridge regression work best when features are on the same scale.
# We put the StandardScaler INSIDE a Pipeline, so it is learned from training data only
# (and, during cross-validation, from each training fold only). This prevents data leakage.

# %% [markdown]
# ## Step 5: Model Training and Evaluation

# %%
print("STEP 5: MODEL TRAINING AND EVALUATION")


def make_model(estimator):
    """Pipeline = StandardScaler followed by the model."""
    return Pipeline([('scaler', StandardScaler()), ('model', estimator)])


def rmse(y_true, y_pred):
    """Root Mean Squared Error: the typical size of a prediction mistake."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# A "baseline" that always predicts the training average. Any useful model must beat it.
baseline = DummyRegressor(strategy='mean').fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)
baseline_rmse = rmse(y_test, baseline_pred)
baseline_mae = mean_absolute_error(y_test, baseline_pred)
print(f"\nBASELINE (always predict the average): RMSE = {baseline_rmse:.2f} | "
      f"MAE = {baseline_mae:.2f} | R2 = {r2_score(y_test, baseline_pred):.4f}")

# Define models to test
models = {
    'Linear Regression': make_model(LinearRegression()),
    'Ridge Regression': make_model(Ridge(alpha=1.0)),
    'Random Forest': make_model(RandomForestRegressor(n_estimators=200, random_state=42)),
    'Gradient Boosting': make_model(GradientBoostingRegressor(n_estimators=100, random_state=42)),
}

# 5-fold cross-validation (shuffled)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Store results
results = {}
predictions = {}

print("\nTraining and evaluating models...")
for name, model in models.items():
    print(f"\n{'-' * 40}")
    print(f"Model: {name}")
    print(f"{'-' * 40}")

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    model_rmse = rmse(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # Cross-validation (on the training data only)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2')

    # Store results
    results[name] = {
        'Test R2': r2,
        'Test RMSE': model_rmse,
        'Test MAE': mae,
        'CV R2 Mean': cv_scores.mean(),
        'CV R2 Std': cv_scores.std()
    }
    predictions[name] = y_pred

    print(f"Test R2 Score: {r2:.4f}")
    print(f"Test RMSE: {model_rmse:.2f}")
    print(f"Test MAE: {mae:.2f}")
    print(f"Cross-validation R2 Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Compare models
print("\nMODEL COMPARISON")
results_df = pd.DataFrame(results).T
print(results_df.round(4))

# %% [markdown]
# ## Step 6: Model Comparison Visualizations

# %%
print("\n" + "=" * 60)
print("STEP 6: MODEL COMPARISON VISUALIZATION")
print("=" * 60)

# 6.1 Model Performance Comparison
model_names = list(results.keys())
x = np.arange(len(model_names))
width = 0.35

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left: R2 score (higher is better)
test_r2 = [results[m]['Test R2'] for m in model_names]
cv_r2 = [results[m]['CV R2 Mean'] for m in model_names]
axes[0].bar(x - width / 2, test_r2, width, label='Test R2', color='#4dabf7')
axes[0].bar(x + width / 2, cv_r2, width, label='Cross-validation R2', color='#51cf66')
axes[0].axhline(0, color='black', linewidth=1)     # R2 = 0 is the "always predict the average" baseline
for i in range(len(model_names)):
    axes[0].text(i - width / 2, test_r2[i] + 0.01, f'{test_r2[i]:.3f}', ha='center', fontsize=9)
    axes[0].text(i + width / 2, cv_r2[i] + 0.01, f'{cv_r2[i]:.3f}', ha='center', fontsize=9)
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_names, rotation=15)
axes[0].set_ylabel('R2 Score (higher is better)', fontsize=12)
axes[0].set_title('R2 Score by Model', fontsize=14, fontweight='bold')
axes[0].set_ylim(0, max(test_r2 + cv_r2) + 0.12)
axes[0].legend(loc='upper left')

# Right: prediction errors (lower is better)
test_rmse = [results[m]['Test RMSE'] for m in model_names]
test_mae = [results[m]['Test MAE'] for m in model_names]
axes[1].bar(x - width / 2, test_rmse, width, label='RMSE', color='#ff6b6b')
axes[1].bar(x + width / 2, test_mae, width, label='MAE', color='#fcc419')
axes[1].axhline(baseline_rmse, color='black', linestyle='--', linewidth=1.5,
                label=f'Baseline RMSE ({baseline_rmse:.1f})')
for i in range(len(model_names)):
    axes[1].text(i - width / 2, test_rmse[i] + 0.5, f'{test_rmse[i]:.1f}', ha='center', fontsize=9)
    axes[1].text(i + width / 2, test_mae[i] + 0.5, f'{test_mae[i]:.1f}', ha='center', fontsize=9)
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_names, rotation=15)
axes[1].set_ylabel('Prediction Error (lower is better)', fontsize=12)
axes[1].set_title('Prediction Error by Model', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, baseline_rmse * 1.2)
axes[1].legend(loc='upper right')

plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
save_figure('11_model_performance_comparison.png')

# %% [markdown]
# Figure 11 - every model beats the baseline (error of about 54 against 73 for always guessing the average),
# but none explains more than about half of the variation (R2 around 0.45).
# The simple linear models do as well as the forest and boosting models, and are better in cross-validation -
# a common result on a small dataset (442 patients).

# %%
# 6.2 Actual vs Predicted
lowest = min(y_test.min(), min(p.min() for p in predictions.values()))
highest = max(y_test.max(), max(p.max() for p in predictions.values()))

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

for idx, (name, y_pred) in enumerate(predictions.items()):
    axes[idx].scatter(y_test, y_pred, alpha=0.7, color='#4dabf7', edgecolor='white', s=50)
    axes[idx].plot([lowest, highest], [lowest, highest], 'r--', linewidth=2, label='Perfect prediction')
    axes[idx].set_title(f'{name}\nR2: {results[name]["Test R2"]:.3f} | RMSE: {results[name]["Test RMSE"]:.1f}',
                        fontsize=12)
    axes[idx].set_xlabel('Actual Progression')
    axes[idx].set_ylabel('Predicted Progression')
    axes[idx].legend(loc='upper left')

plt.tight_layout()
save_figure('12_actual_vs_predicted.png')

# %% [markdown]
# Figure 12 - the points follow the red line only loosely: the models capture the trend but with a lot of scatter.
# Very high actual values tend to be under-predicted and low ones over-predicted, which is typical when the
# features explain only about half of the variation.

# %%
# 6.3 Residual Plots (residual = actual - predicted)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

for idx, (name, y_pred) in enumerate(predictions.items()):
    residuals = y_test - y_pred
    axes[idx].scatter(y_pred, residuals, alpha=0.7, color='#51cf66', edgecolor='white', s=50)
    axes[idx].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[idx].set_title(f'{name}\nResidual Std: {residuals.std():.1f}', fontsize=12)
    axes[idx].set_xlabel('Predicted Progression')
    axes[idx].set_ylabel('Residual (Actual - Predicted)')

plt.tight_layout()
save_figure('13_residual_plots.png')

# %% [markdown]
# Figure 13 - the residuals are scattered around zero with no clear curve, so the models are not systematically wrong.
# The remaining spread (about 54 points) is the part the available features cannot explain.

# %%
# 6.4 Feature Importance (Random Forest)
rf_model = models['Random Forest'].named_steps['model']
feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(12, 8))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Random Forest Feature Importance', fontsize=16, fontweight='bold')
for i, v in enumerate(feature_importance['Importance']):
    plt.text(v + 0.003, i, f'{v:.3f}', va='center')
plt.xlim(0, feature_importance['Importance'].max() * 1.12)
save_figure('14_feature_importance.png')

print("All comparison visualizations saved to output directory!")

# %% [markdown]
# Figure 14 - the engineered feature bmi_x_bp ranks first, followed by bmi and ltg.
# is_obese hardly matters because bmi already contains the same information.

# %% [markdown]
# ## Step 7: Hyperparameter Tuning (Best Model)
#
# The best model is chosen using **cross-validation on the training data** (not the test set),
# so the test set stays a fair, untouched exam.

# %%
print("STEP 7: HYPERPARAMETER TUNING")

# Find the best performing model (highest cross-validation R2)
best_model_name = results_df['CV R2 Mean'].idxmax()
print(f"Best performing model (by cross-validation): {best_model_name}")

# Parameter grids for each model ("model__" means: a setting of the model inside the Pipeline)
param_grids = {
    'Linear Regression': {
        # Plain linear regression has almost nothing to tune
        'model__positive': [False, True]
    },
    'Ridge Regression': {
        'model__alpha': [0.01, 0.1, 1, 10, 30, 100, 300]
    },
    'Random Forest': {
        'model__n_estimators': [100, 200],
        'model__max_depth': [3, 5, 8],
        'model__min_samples_leaf': [3, 5, 10],
        'model__max_features': ['sqrt', 0.5]
    },
    'Gradient Boosting': {
        'model__n_estimators': [50, 100, 200],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__max_depth': [2, 3, 4],
        'model__subsample': [0.7, 1.0]
    }
}

print(f"\nTuning {best_model_name} hyperparameters...")
grid_search = GridSearchCV(models[best_model_name], param_grids[best_model_name],
                           cv=cv, scoring='r2', n_jobs=1)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best cross-validation R2 score: {grid_search.best_score_:.4f}")

# Evaluate the tuned model on the test set
final_model = grid_search.best_estimator_
y_pred_final = final_model.predict(X_test)

final_results = {
    'R2': r2_score(y_test, y_pred_final),
    'RMSE': rmse(y_test, y_pred_final),
    'MAE': mean_absolute_error(y_test, y_pred_final)
}

print(f"\nUntuned {best_model_name} test R2: {results[best_model_name]['Test R2']:.4f}")
print(f"Tuned   {best_model_name} test R2: {final_results['R2']:.4f}")
print(f"\nFinal model - test RMSE: {final_results['RMSE']:.2f}")
print(f"Final model - test MAE : {final_results['MAE']:.2f}")
print(f"(The baseline that always predicts the average has RMSE {baseline_rmse:.2f})")

# %% [markdown]
# ## Step 8: Save the Best Model

# %%
print("STEP 8: SAVING THE BEST MODEL")

# Save the final model (the Pipeline already contains the scaler)
model_path = os.path.join(MODEL_DIR, 'diabetes_best_model.pkl')
joblib.dump(final_model, model_path)
print(f"Best model saved to: {rel(model_path)}")

# Save the list of features the model expects (in the right order)
features_path = os.path.join(MODEL_DIR, 'feature_names.pkl')
joblib.dump(feature_names, features_path)
print(f"Feature names saved to: {rel(features_path)}")

# Save a small human-readable results file
results_path = os.path.join(MODEL_DIR, 'model_results.json')
with open(results_path, 'w') as f:
    json.dump({
        'best_model': best_model_name,
        'best_parameters': {k: (v if v is None or isinstance(v, (str, int, float)) else str(v))
                            for k, v in grid_search.best_params_.items()},
        'test_metrics': {k: round(float(v), 4) for k, v in final_results.items()},
        'baseline_rmse': round(baseline_rmse, 4),
        'features_used': feature_names
    }, f, indent=4)
print(f"Results summary saved to: {rel(results_path)}")

# %% [markdown]
# ## Step 9: Use the Saved Model on New Patients
#
# This proves the saved files work: we load them from disk and predict again.

# %%
print("STEP 9: PREDICTING WITH THE SAVED MODEL")

loaded_model = joblib.load(model_path)
loaded_features = joblib.load(features_path)

# (a) Five patients from the test set, pretending they are new
print("\nFive patients from the test set:")
sample = X_test[loaded_features].head(5)
sample_pred = loaded_model.predict(sample)
for i, (idx, predicted) in enumerate(zip(sample.index, sample_pred)):
    actual = y_test.loc[idx]
    print(f"Patient {i + 1}: predicted = {predicted:6.1f} | actual = {actual:6.1f} | "
          f"difference = {predicted - actual:+6.1f}")

# (b) A completely new patient typed by hand (made-up example values, NOT a real patient)
print("\nA brand-new example patient (typed by hand):")
new_patient = pd.DataFrame([{
    'age': 55, 'sex': 2, 'bmi': 29.5, 'bp': 100.0,
    'tc': 200, 'ldl': 120.0, 'hdl': 45.0, 'tch': 4.5, 'ltg': 4.9, 'glu': 95
}])
new_patient_ready = prepare_features(new_patient)[loaded_features]   # same preparation as the training data
new_prediction = loaded_model.predict(new_patient_ready)[0]
print(new_patient.to_dict(orient='records')[0])
print(f"Predicted disease progression: {new_prediction:.1f}  "
      f"(typical range in the data: {df['progression'].min():.0f} to {df['progression'].max():.0f}, "
      f"average {df['progression'].mean():.0f})")

# The reloaded model must give exactly the same answers as the model in memory
same_predictions = np.allclose(loaded_model.predict(X_test), final_model.predict(X_test))
print(f"\nSaved model gives identical predictions to the trained model: {same_predictions}")

# %% [markdown]
# ## Step 10: Summary Report

# %%
print("PROJECT SUMMARY REPORT")

print(f"""
PROJECT: Diabetes Disease Progression Prediction

DATASET INFORMATION:
- Total samples: {len(df)}
- Original features: {len(feature_cols)}
- Average progression: {df['progression'].mean():.1f} (range {df['progression'].min():.0f} to {df['progression'].max():.0f})

DATA PREPARATION:
- Missing values: {int(df[feature_cols].isnull().sum().sum())} (nothing to fill)
- Duplicate rows removed: {duplicates}
- patient_id: Dropped (only a row number)
- Sex: Encoded (codes 1 and 2 became 0 and 1)
- Features created: ldl_hdl_ratio, bmi_x_bp, is_obese
- Features used by the model: {len(feature_names)}
- Scaling: StandardScaler inside a Pipeline (no data leakage)

MODEL PERFORMANCE (test set, before tuning):
""")

print(f"Baseline (always the average): RMSE {baseline_rmse:.2f}")
for name, scores in results.items():
    print(f"{name}:")
    print(f"  - R2: {scores['Test R2']:.4f}")
    print(f"  - RMSE: {scores['Test RMSE']:.2f}")
    print(f"  - MAE: {scores['Test MAE']:.2f}")
    print(f"  - CV R2: {scores['CV R2 Mean']:.4f} (+/- {scores['CV R2 Std']:.4f})")

print(f"\nBEST MODEL: {best_model_name} (tuned)")
print(f"Final Test R2:   {final_results['R2']:.4f}")
print(f"Final Test RMSE: {final_results['RMSE']:.2f}")
print(f"Final Test MAE:  {final_results['MAE']:.2f}")

print("\nOUTPUT FILES GENERATED:")
print(f"  - Data directory: {rel(DATA_DIR)}/")
print(f"  - Output directory: {rel(OUTPUT_DIR)}/ (14 visualizations)")
print(f"  - Model directory: {rel(MODEL_DIR)}/ (3 files)")

print("\nNOTE: This is an educational project and must not be used for real medical decisions.")
