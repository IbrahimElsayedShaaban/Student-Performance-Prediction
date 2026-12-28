# 🎓 EduPredict-ML | Student Performance Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-orange)
![Data Science](https://img.shields.io/badge/Data%20Science-Analytics-green)
![GUI](https://img.shields.io/badge/GUI-Tkinter-red)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

**EduPredict-ML** is an End-to-End Data Science and Machine Learning desktop application developed using Python and Tkinter.

The application integrates student datasets from two sources (`student-fra.csv` and `student-can.csv`) and provides a complete workflow for data preprocessing, statistical analysis, data visualization, and predictive modeling.

The main objective is to analyze student academic performance and predict the final grade (`G3`) using a **Random Forest Regressor** through an interactive desktop interface.

## 🎯 Project Objectives

- Integrate and preprocess student datasets from multiple sources.
- Perform statistical analysis to understand student performance patterns.
- Explore relationships between academic and student-related features.
- Apply data cleaning and transformation techniques.
- Build a Machine Learning model to predict final student grades.
- Evaluate predictive performance using regression metrics.
- Develop an interactive desktop application for data exploration and prediction.

## ✨ Key Features

### 1. Data Preprocessing

- Merge student datasets from two sources.
- Handle missing values and duplicate records.
- Detect and filter outliers using the Interquartile Range (IQR) method.
- Encode categorical features.
- Apply Binning and Mean Smoothing techniques.
- Preserve pre-smoothed data for comparison and analysis.

### 2. Statistical Analysis

Calculate and compare eight statistical measures across pre- and post-processing stages:

- Mean
- Median
- Mode
- Standard Deviation
- Variance
- Skewness
- Kurtosis
- Covariance with the final grade (`G3`)

### 3. Data Visualization

The application provides visualizations to explore student performance and dataset characteristics:

- Correlation Heatmap.
- Grade Distribution Histograms (`G1`, `G2`, `G3`).
- Study Time Distribution.
- Scatter Plots.
- Model Evaluation Visualizations.

### 4. Machine Learning – Random Forest Regression

The project uses **Random Forest Regressor**, an ensemble learning algorithm, to predict students' final academic grades (`G3`).

Key components:

- Train a Random Forest Regression model using Scikit-learn.
- Use student-related features to predict final academic performance.
- Evaluate model performance using the R² Score.
- Visualize model evaluation results.
- Integrate the trained model into the desktop application.

**Machine Learning Approach:**

| Component | Description |
|---|---|
| Algorithm | Random Forest Regressor |
| Learning Type | Supervised Learning |
| Problem Type | Regression |
| Target Variable | G3 |

### 5. Interactive Desktop Application

Developed using Tkinter, the application provides an interactive interface that allows users to:

- Explore statistical analysis results.
- View data visualizations.
- Enter student-related information.
- Validate user inputs.
- Predict students' final grades dynamically.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Tkinter | Desktop GUI development |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| SciPy | Statistical analysis |
| Scikit-learn | Machine Learning and Random Forest Regression |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |

## 📊 Data Processing Techniques

| Technique | Application |
|---|---|
| Data Integration | Combining multiple datasets |
| Missing Value Handling | Improving data quality |
| Duplicate Removal | Eliminating repeated records |
| IQR | Outlier detection and filtering |
| Encoding | Transforming categorical features |
| Binning | Grouping continuous values |
| Mean Smoothing | Reducing noise in data |
| Statistical Analysis | Exploring data distributions |
| Correlation Analysis | Understanding feature relationships |

## 📈 Model Evaluation

The Random Forest Regressor is evaluated using the R² Score to measure how well the model explains variations in students' final grades.

The application also provides visual representations of model evaluation results to support the analysis of predictive performance.

## 🖥️ Application Screenshots

### 1. Main Application Interface

The desktop application provides an interactive environment for exploring student data and accessing the available analysis features.
https://github.com/IbrahimElsayedShaaban/Student-Performance-Prediction/blob/aa2149c616bec67bf5d217cc6ded176e5e4fbfe9/EduPredict-ML/Main%20Interface.jpeg
### 2. Correlation Analysis

A correlation heatmap used to explore relationships between dataset features and understand their associations with student academic performance.

![Correlation Heatmap](correlation-heatmap.jpeg)

### 3. Random Forest Model Evaluation

Visualization of the predictive model's evaluation results.

![Model Evaluation](model-evaluation.jpeg)

## 📁 Project Structure

```text
EduPredict-ML/
│
├── Correlation Heatmap.jpeg
├── Main Interface.jpeg
├── Model Evaluation.jpeg
│
├── README.md
├── main.py
├── gui.py
├── model.py
├── data_preprocessing.py
│
├── student-can.csv
└── student-fra.csv
```

## 🚀 Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/IbrahimElsayedShaaban/Student-Performance-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Student-Performance-Prediction/EduPredict-ML
```

### 3. Install Dependencies

Install the required Python libraries:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn
```

### 4. Run the Application

```bash
python main.py
```

## 💡 Project Outcomes

EduPredict-ML demonstrates the practical application of Data Science and Machine Learning techniques in educational analytics.

By combining data preprocessing, statistical analysis, visualization, and Random Forest Regression, the application transforms raw student data into meaningful insights and predictive results.

The project provides an interactive environment for exploring academic performance patterns and predicting students' final grades.

## 👨‍💻 Author

**Ibrahim El-Sayed Shaaban Mostafa**

Information Technology Graduate | Data Science & Machine Learning Enthusiast

GitHub: [IbrahimElsayedShaaban](https://github.com/IbrahimElsayedShaaban)

---

⭐ If you find this project interesting, feel free to explore the repository!
