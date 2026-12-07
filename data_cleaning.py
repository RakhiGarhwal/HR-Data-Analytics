"""
Week 1 Task: HR Data Collection & Preparation
Project: HR Data Quality & Employee Analytics (YuvaIntern HR Data Analyst Internship)
Author: Rakhi Garhwal
Dataset: IBM HR Analytics Employee Attrition & Performance (WA_Fn-UseC_-HR-Employee-Attrition.csv)
"""

import pandas as pd
import numpy as np

# 1. Load Raw Dataset
RAW_FILE_PATH = "data/raw_hr_data.csv"  # Rename original WA_Fn-UseC_-HR-Employee-Attrition.csv
CLEAN_FILE_PATH = "data/cleaned_hr_data.csv"

df_raw = pd.read_csv(RAW_FILE_PATH)
print(f"Raw Dataset Shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")

# 2. Initial Data Quality Audit
missing_values = df_raw.isnull().sum().sum()
duplicate_rows = df_raw.duplicated().sum()
print(f"Total Missing Values: {missing_values}")
print(f"Total Exact Duplicate Rows: {duplicate_rows}")

# Identify zero-variance (constant) columns
constant_cols = [col for col in df_raw.columns if df_raw[col].nunique() <= 1]
print(f"Zero-Variance Columns Identified: {constant_cols}")

# 3. Data Cleaning & Transformation
df_clean = df_raw.copy()

# Step 3a: Remove exact duplicates if any exist
df_clean = df_clean.drop_duplicates()

# Step 3b: Drop zero-variance columns (EmployeeCount=1, Over18='Y', StandardHours=80)
# Rationale: Constant attributes carry zero analytical variance and add noise to modeling/reporting.
df_clean = df_clean.drop(columns=constant_cols)

# Step 3c: Correct Data Types (Treat EmployeeNumber as a categorical string identifier)
df_clean["EmployeeNumber"] = df_clean["EmployeeNumber"].astype(str)

# Step 3d: Standardize Categorical Text Formats (Replace underscores in BusinessTravel)
df_clean["BusinessTravel"] = df_clean["BusinessTravel"].str.replace("_", " ", regex=False)

# Step 3e: Map Ordinal Numeric Codes to Human-Readable Labels for Reporting & Visualization
education_map = {
    1: "1 - Below College",
    2: "2 - College",
    3: "3 - Bachelor",
    4: "4 - Master",
    5: "5 - Doctor"
}

satisfaction_map = {
    1: "1 - Low",
    2: "2 - Medium",
    3: "3 - High",
    4: "4 - Very High"
}

worklife_map = {
    1: "1 - Bad",
    2: "2 - Good",
    3: "3 - Better",
    4: "4 - Best"
}

df_clean["Education_Label"] = df_clean["Education"].map(education_map)
df_clean["JobSatisfaction_Label"] = df_clean["JobSatisfaction"].map(satisfaction_map)
df_clean["EnvironmentSatisfaction_Label"] = df_clean["EnvironmentSatisfaction"].map(satisfaction_map)
df_clean["WorkLifeBalance_Label"] = df_clean["WorkLifeBalance"].map(worklife_map)

# 4. Post-Cleaning Validation
assert df_clean.isnull().sum().sum() == 0, "Validation Failed: Missing values found!"
assert df_clean.duplicated().sum() == 0, "Validation Failed: Duplicate rows found!"
assert df_clean["EmployeeNumber"].nunique() == len(df_clean), "Validation Failed: EmployeeNumber not unique!"
assert (df_clean["Age"] >= 18).all() and (df_clean["Age"] <= 100).all(), "Validation Failed: Invalid Age range!"
assert (df_clean["MonthlyIncome"] > 0).all(), "Validation Failed: Non-positive MonthlyIncome!"

print("\n--- Post-Cleaning Summary Statistics ---")
print(f"Cleaned Dataset Shape: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
print(f"Average Age: {df_clean['Age'].mean():.2f} years (Min: {df_clean['Age'].min()}, Max: {df_clean['Age'].max()})")
print(f"Average Monthly Income: ${df_clean['MonthlyIncome'].mean():,.2f} (Median: ${df_clean['MonthlyIncome'].median():,.2f})")
print(f"Overall Attrition Rate: {(df_clean['Attrition'] == 'Yes').mean() * 100:.2f}%")

# 5. Export Cleaned Dataset
df_clean.to_csv(CLEAN_FILE_PATH, index=False)
print(f"\nCleaned dataset successfully saved to {CLEAN_FILE_PATH}")
