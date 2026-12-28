import tkinter as tk
from data_preprocessing import preprocess_data
from model import train_model
from gui import StudentPredictorApp


def main():
    # Step 1: Preprocess the data
    data, data_before_smoothing, le_dict, categorical_cols, numerical_cols, binning_ranges = preprocess_data()

    # Step 2: Train the model
    rf_model, X_columns, train_score, test_score, y_test_binned, y_pred_binned, labels = train_model(data)

    # Step 3: Run the GUI
    root = tk.Tk()
    StudentPredictorApp(
        root=root,
        model=rf_model,
        le_dict=le_dict,
        numerical_cols=numerical_cols,
        X_columns=X_columns,
        data=data,
        data_before_smoothing=data_before_smoothing,
        categorical_cols=categorical_cols,
        binning_ranges=binning_ranges,
        train_score=train_score,
        test_score=test_score,
        y_test_binned=y_test_binned,
        y_pred_binned=y_pred_binned,
        labels=labels,
    )
    root.mainloop()


if __name__ == "__main__":
    main()

