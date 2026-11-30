# Predicting Student Marks from Study Hours using Linear Regression

A beginner-friendly machine learning project implementing **Simple Linear Regression** in Python using `pandas` and `scikit-learn` to predict student exam scores (`Marks`) based on the number of hours studied (`Hours`).

---

## 📋 Overview

This repository demonstrates an end-to-end supervised learning workflow:
1. Loading and inspecting tabular data from a CSV file (`study_marks.csv`).
2. Checking for missing values and preparing feature/target variables (`X` and `y`).
3. Splitting the dataset into **80% training** and **20% testing** subsets.
4. Training a `LinearRegression` model to learn the best-fit line ($y = mx + c$).
5. Evaluating model accuracy using **Mean Squared Error (MSE)** and **$R^2$ Score**.
6. Predicting marks for unseen study hours (e.g., **7.5 hours**).

---

## 📊 Dataset (`study_marks.csv`)

The dataset contains 10 records mapping daily study hours to corresponding exam marks:

| Hours | Marks |
| :---: | :---: |
| 1     | 35    |
| 2     | 40    |
| 3     | 45    |
| 4     | 55    |
| 5     | 60    |
| 6     | 65    |
| 7     | 75    |
| 8     | 80    |
| 9     | 88    |
| 10    | 95    |

---

## 🛠️ Technologies Used

* **Python 3.8+**
* **pandas** – Data loading, inspection, and manipulation
* **scikit-learn** – Train/test splitting, `LinearRegression` model, and evaluation metrics (`mean_squared_error`, `r2_score`)
* **matplotlib** *(optional)* – Visualizing the regression line against actual data points

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/linear-regression-study-marks.git
cd linear-regression-study-marks
```

### 2. Install Dependencies
```bash
pip install pandas scikit-learn matplotlib
```

### 3. Run the Script
Make sure `study_marks.csv` is in the same directory as your Python script or Jupyter/Colab notebook, then run:
```bash
python linear_regression.py
```

---

## 💻 Example Code

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load dataset
df = pd.read_csv("study_marks.csv")
print(df.head())

# 2. Check for missing values
print(df.isnull().sum())

# 3. Define features (X) and target (y)
X = df[["Hours"]]
y = df["Marks"]

# 4. Split into 80% Train and 20% Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Model parameters
print(f"Slope (m): {model.coef_[0]:.4f}")
print(f"Intercept (c): {model.intercept_:.4f}")

# 7. Evaluate on test data
y_pred = model.predict(X_test)
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred):.4f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")

# 8. Predict marks for 7.5 hours of study
new_hours = pd.DataFrame({"Hours": [7.5]})
predicted_marks = model.predict(new_hours)[0]
print(f"Predicted marks for 7.5 hours: {predicted_marks:.2f}")
```

---

## 📈 Sample Output

```text
Slope (m): 6.7241
Intercept (c): 26.7672
Mean Squared Error (MSE): 0.2792
R2 Score: 0.9995
Predicted marks for 7.5 hours: 77.20
```

* **Slope ($m \approx 6.72$):** Each additional hour of study increases predicted marks by roughly $6.72$ points.
* **Intercept ($c \approx 26.77$):** Baseline value where the regression line crosses $0$ hours.
* **$R^2$ Score ($\approx 0.9995$):** Indicates a strong linear fit on the test split.

---

## 📁 Project Structure

```text
├── study_marks.csv         # Input dataset (Hours vs. Marks)
├── linear_regression.py    # Python implementation of the model
└── README.md               # Project documentation
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
