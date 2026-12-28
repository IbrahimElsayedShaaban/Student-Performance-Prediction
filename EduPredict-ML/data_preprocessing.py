from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_data(base_dir=None):
    script_dir = Path(__file__).resolve().parent
    data_dir = Path(base_dir) if base_dir is not None else script_dir

    # Load the datasets safely regardless of working directory
    fra_path = data_dir / "student-fra.csv"
    ca_path = data_dir / "student-can.csv"

    if not fra_path.exists() and (script_dir.parent / "student-fra.csv").exists():
        data_dir = script_dir.parent
        fra_path = data_dir / "student-fra.csv"
        ca_path = data_dir / "student-can.csv"

    fra_data = pd.read_csv(fra_path)
    ca__data = pd.read_csv(ca_path)

    # Add 'subject' column to distinguish datasets
    fra_data["subject"] = "Fra"
    ca__data["subject"] = "ca_"

    # Concatenate the datasets
    data = pd.concat([fra_data, ca__data], axis=0, ignore_index=True)
    print(f"Total rows after concatenation: {len(data)}")

    # Step 1: Data Preprocessing and Cleaning
    # 1.1 Data Reduction: Remove low-impact columns if present
    cols_to_drop = [c for c in ["nursery", "romantic"] if c in data.columns]
    if cols_to_drop:
        data = data.drop(cols_to_drop, axis=1)
        print(f"Columns removed for data reduction: {', '.join(cols_to_drop)}")
    print(f"Remaining columns: {data.columns.tolist()}")

    numerical_cols = [
        "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
        "famrel", "freetime", "goout", "Dalc", "Walc", "health",
        "absences", "G1", "G2", "G3"
    ]

    # 1.2 Check and fill missing values cleanly
    print("Missing values before cleaning:\n", data.isnull().sum())
    for col in data.columns:
        if data[col].isnull().sum() > 0:
            if col in numerical_cols:
                data[col] = data[col].fillna(data[col].mean())
            else:
                mode_vals = data[col].mode(dropna=True)
                if not mode_vals.empty:
                    data[col] = data[col].fillna(mode_vals.iloc[0])

    # 1.3 Remove duplicates
    print(f"Number of duplicate rows before: {data.duplicated().sum()}")
    data = data.drop_duplicates().reset_index(drop=True)

    # 1.4 Validate ranges for key columns
    for col in ["G1", "G2", "G3"]:
        if col in data.columns:
            data = data[data[col].between(0, 20)]
            print(f"Rows with invalid {col} removed. Remaining rows: {len(data)}")

    if "age" in data.columns:
        data = data[data["age"].between(15, 22)]
        print(f"Rows with invalid age removed. Remaining rows: {len(data)}")

    # 1.5 Remove outliers for G3 and absences per subject
    def remove_outliers(df, column):
        if df.empty or column not in df.columns:
            return df
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

    fra_data_clean = data[data["subject"] == "Fra"].copy()
    ca__data_clean = data[data["subject"] == "ca_"].copy()

    for target_col in ["G3", "absences"]:
        fra_data_clean = remove_outliers(fra_data_clean, target_col)
        print(f"Rows after removing {target_col} outliers (Fra): {len(fra_data_clean)}")

        ca__data_clean = remove_outliers(ca__data_clean, target_col)
        print(f"Rows after removing {target_col} outliers (ca_): {len(ca__data_clean)}")

    data = pd.concat([fra_data_clean, ca__data_clean], axis=0, ignore_index=True)
    print(f"Total rows after outlier removal: {len(data)}")

    # Step 2: Handle categorical variables
    categorical_cols = [
        "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
        "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
        "higher", "internet", "subject"
    ]

    binary_cols = [
        "school", "sex", "address", "famsize", "Pstatus", "schoolsup",
        "famsup", "paid", "activities", "higher", "internet", "subject"
    ]
    le_dict = {}
    for col in binary_cols:
        if col in data.columns:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            le_dict[col] = le

    multi_class_cols = [c for c in ["Mjob", "Fjob", "reason", "guardian"] if c in data.columns]
    if multi_class_cols:
        data = pd.get_dummies(data, columns=multi_class_cols, drop_first=True, dtype=int)

    # Step 3: Handle numerical variables with Binning and Smoothing
    binning_ranges = {
        "age": [15, 17, 19, 22],
        "Medu": [0, 2, 4],
        "Fedu": [0, 2, 4],
        "traveltime": [1, 2, 3, 4],
        "studytime": [1, 2, 3, 4],
        "failures": [0, 1, 3],
        "famrel": [1, 3, 5],
        "freetime": [1, 3, 5],
        "goout": [1, 3, 5],
        "Dalc": [1, 3, 5],
        "Walc": [1, 3, 5],
        "health": [1, 3, 5],
        "absences": [0, 10, 20, 93],
        "G1": [0, 10, 15, 20],
        "G2": [0, 10, 15, 20],
        "G3": [0, 10, 15, 20],
    }

    # Keep a copy before smoothing for GUI prediction and statistics
    data_before_smoothing = data.copy()

    # Apply Binning and Smoothing by Mean
    for col in numerical_cols:
        if col not in data.columns or col not in binning_ranges:
            continue
        bins = binning_ranges[col]
        bin_series = pd.cut(data[col], bins=bins, labels=False, include_lowest=True)
        bin_means = data.groupby(bin_series, observed=False)[col].mean()
        smoothed = bin_series.map(bin_means)
        data[col] = smoothed.fillna(data[col])

    return data, data_before_smoothing, le_dict, categorical_cols, numerical_cols, binning_ranges
