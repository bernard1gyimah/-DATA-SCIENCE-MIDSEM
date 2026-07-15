"""
BCS 404 - Titanic Data Science Project
Variant 1: straightforward procedural script, blue/teal colour theme.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

FIGURES_DIR = "figures"
DATA_PATH = "data/titanic.csv"

# ============================================================
# Task 1: Data Acquisition
# ============================================================
titanic_df = pd.read_csv(DATA_PATH)
print("Dataset dimensions (rows, columns):", titanic_df.shape)
print("Column names:", list(titanic_df.columns))
print(titanic_df.head())
print(titanic_df.dtypes)

# ============================================================
# Task 2: Data Cleaning
# ============================================================
print("\nMissing values per column:\n", titanic_df.isnull().sum())
print("\nNumber of duplicated rows:", titanic_df.duplicated().sum())

clean_df = titanic_df.copy()
age_median = clean_df["Age"].median()
clean_df["Age"] = clean_df["Age"].fillna(age_median)

embarked_mode = clean_df["Embarked"].mode()[0]
clean_df["Embarked"] = clean_df["Embarked"].fillna(embarked_mode)

# Cabin is ~77% empty, so it carries too little information to impute sensibly
clean_df = clean_df.drop(columns=["Cabin"])
clean_df = clean_df.drop_duplicates()

print("\nMissing values after cleaning:\n", clean_df.isnull().sum())
print("Cleaned shape:", clean_df.shape)

# ============================================================
# Task 3: Data Visualisation (blue / teal palette)
# ============================================================

# 3.1 Histogram of ages
plt.figure()
plt.hist(clean_df["Age"], bins=30, color="#1f6f8b", edgecolor="white")
plt.title("Distribution of Passenger Ages")
plt.xlabel("Age (years)")
plt.ylabel("Frequency")
plt.savefig(f"{FIGURES_DIR}/1_age_histogram.png", dpi=150, bbox_inches="tight")
plt.close()

# 3.2 Passenger class distribution
plt.figure()
sns.countplot(x="Pclass", data=clean_df, hue="Pclass", palette="GnBu_d", legend=False)
plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)")
plt.ylabel("Number of Passengers")
plt.savefig(f"{FIGURES_DIR}/2_pclass_bar.png", dpi=150, bbox_inches="tight")
plt.close()

# 3.3 Boxplot of age by class
plt.figure()
sns.boxplot(x="Pclass", y="Age", data=clean_df, hue="Pclass", palette="crest", legend=False)
plt.title("Age Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Age (years)")
plt.savefig(f"{FIGURES_DIR}/3_age_by_pclass_box.png", dpi=150, bbox_inches="tight")
plt.close()

# 3.4 Age vs Fare scatter
plt.figure()
plt.scatter(clean_df["Age"], clean_df["Fare"], alpha=0.5, c="#0f7d8c", edgecolor="#0a3d47")
plt.title("Age vs Fare")
plt.xlabel("Age (years)")
plt.ylabel("Fare (\u00a3)")
plt.savefig(f"{FIGURES_DIR}/4_age_vs_fare_scatter.png", dpi=150, bbox_inches="tight")
plt.close()

# 3.5 Correlation heatmap
numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
correlation_matrix = clean_df[numeric_cols].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="PuBu", fmt=".2f", square=True)
plt.title("Correlation Heatmap of Numerical Variables")
plt.savefig(f"{FIGURES_DIR}/5_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# 3.6 Pairplot
pair_grid = sns.pairplot(clean_df[numeric_cols], hue="Survived", palette="viridis", diag_kind="hist")
pair_grid.fig.suptitle("Pairplot of Selected Numerical Variables (coloured by Survival)", y=1.02)
pair_grid.savefig(f"{FIGURES_DIR}/6_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nCorrelation matrix:\n", correlation_matrix)

# ============================================================
# Task 4: Statistical Analysis
# ============================================================
print("\nDescriptive statistics:\n", clean_df[numeric_cols].describe())
print("\nSurvived value counts:\n", clean_df["Survived"].value_counts())
print("\nSex value counts:\n", clean_df["Sex"].value_counts())
print("\nPclass value counts:\n", clean_df["Pclass"].value_counts())
print("\nEmbarked value counts:\n", clean_df["Embarked"].value_counts())

unstacked_corr = correlation_matrix.unstack()
unstacked_corr = unstacked_corr[unstacked_corr != 1].drop_duplicates()
strongest_positive_pair = unstacked_corr.idxmax()
strongest_negative_pair = unstacked_corr.idxmin()
print(f"\nStrongest positive correlation: {strongest_positive_pair} = {unstacked_corr.max():.3f}")
print(f"Strongest negative correlation: {strongest_negative_pair} = {unstacked_corr.min():.3f}")

# ============================================================
# Task 5: Machine Learning - Logistic Regression
# ============================================================
model_df = clean_df.copy()

sex_encoder = LabelEncoder()
model_df["Sex_enc"] = sex_encoder.fit_transform(model_df["Sex"])

embarked_encoder = LabelEncoder()
model_df["Embarked_enc"] = embarked_encoder.fit_transform(model_df["Embarked"])

predictor_cols = ["Pclass", "Sex_enc", "Age", "SibSp", "Parch", "Fare", "Embarked_enc"]
X = model_df[predictor_cols]
y = model_df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

logreg_model = LogisticRegression(max_iter=1000)
logreg_model.fit(X_train, y_train)
y_pred = logreg_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
report_text = classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"])

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print("Confusion Matrix:\n", conf_matrix)
print("Classification Report:\n", report_text)

plt.figure(figsize=(6, 5))
sns.heatmap(
    conf_matrix,
    annot=True,
    fmt="d",
    cmap="PuBu",
    xticklabels=["Did Not Survive", "Survived"],
    yticklabels=["Did Not Survive", "Survived"],
)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(f"{FIGURES_DIR}/7_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

clean_df.to_csv("data/titanic_clean.csv", index=False)
print("\nDone.")
