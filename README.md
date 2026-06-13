# 🚗 ValueCar: Used Car Price Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://used-car-price-prediction-emqrddbopbscxcvv79waam.streamlit.app)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange)](https://scikit-learn.org/stable/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**ValueCar** is a premium, interactive web application that estimates the fair market value of used cars. Powered by a hyperparameter-tuned **Gradient Boosting Regressor**, the model fits 13 critical vehicle dimensions to historical sales data to make accurate price predictions.

🔗 **Try the Live Web App:** [ValueCar on Streamlit](https://used-car-price-prediction-emqrddbopbscxcvv79waam.streamlit.app)

---

## 📊 Model Performance & Insights

We evaluated **10 different regression models** and tuned their hyperparameters using `RandomizedSearchCV`. The comparison of the optimized models on the test set is detailed below:

| Model | Test $R^2$ Score |
| :--- | :---: |
| **Gradient Boosting Regressor (Best Model)** | **92.62%** |
| XGBoost Regressor | 92.43% |
| Random Forest Regressor | 92.30% |
| K-Neighbors Regressor | 88.28% |
| Ridge Regression | 73.66% |
| Lasso Regression | 73.15% |
| Linear Regression | 73.14% |
| AdaBoost Regressor | 72.88% |
| Support Vector Regressor (SVR) | 52.49% |
| Decision Tree Regressor | 51.00% |

### Selected Model Hyperparameters (`Gradient Boosting`):
* `n_estimators`: 1000
* `max_depth`: 5
* `min_samples_split`: 8
* `max_features`: 'sqrt'
* `loss`: 'huber'
* `criterion`: 'friedman_mse'

---

## 🛠️ Machine Learning Pipeline

1. **Data Cleaning & Extraction**:
   * Extracted numeric values from raw text columns: `mileage` (kmpl/km/kg), `engine` (CC), and `max_power` (BHP).
   * Parsed highly irregular `torque` strings, converting metric unit `kgm` to Newton-meters (`Nm`) using a conversion factor of `9.8`, and separated the working `RPM` ranges.
   * Extracted the manufacturer `company` name from the vehicle name column.
2. **Preprocessing**:
   * Structured a custom `ColumnTransformer` to prevent data leakage.
   * **Categorical (Nominal)**: One-Hot Encoded (`fuel`, `seller_type`, `transmission`, `company`).
   * **Categorical (Ordinal)**: Ordinal Encoded (`owner` status: First to Fourth).
   * **Numeric**: Standardized using `StandardScaler`.

---

## 📂 Project Structure

```text
├── Models/
│   ├── model.pkl               # Pickled Gradient Boosting Regressor
│   └── preprocessor.pkl        # Pickled preprocessing ColumnTransformer
├── Notebooks/
│   ├── Car details.csv          # Raw Dataset
│   ├── Cleaned_Car_Data.csv     # Cleaned Dataset 
│   ├── Data_Cleaning.ipynb      # Step-by-Step Data Parsing & Cleaning
│   ├── EDA_FE_Data_Visualization.ipynb # Exploratory Analysis & Feature Engineering
│   └── Model_Training.ipynb     # Model Selection, Tuning & Evaluation
├── app.py                      # Streamlit Web App Interface
├── requirements.txt            # Python Dependencies
└── README.md                   # Project Documentation
```

---

## 💻 Running the App Locally

Follow these steps to run the web application locally:

### 1. Clone the Repository
```bash
git clone https://github.com/Dhruvit-Jalodhara/Used-Car-Price-Prediction.git
cd Used-Car-Price-Prediction
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Server
```bash
streamlit run app.py
```

---

## 🎨 UI/UX Features of the App
* **Glassmorphic Theme**: Sleek dark-mode aesthetic with interactive elements.
* **Smart Input Validations**: Slider ranges and inputs calibrated to real training data limits.
* **Prominent Price Cards**: Outputs are dynamically formatted in standard Indian Lakhs or raw Rupees (INR).
* **Performance Insight Sidebar**: Educates users on model accuracy metrics ($R^2$ score and MAE).

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
