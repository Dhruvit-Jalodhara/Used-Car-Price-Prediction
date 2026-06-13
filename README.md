# 🚗 ValueCar: Used Car Price Prediction

🔗 **Live Web Application:** [used-car-price-prediction-emqrddbopbscxcvv79waam.streamlit.app](https://used-car-price-prediction-emqrddbopbscxcvv79waam.streamlit.app)

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange.svg)](https://scikit-learn.org/stable/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-red.svg)](https://streamlit.io)

**ValueCar** is a premium, interactive web application that estimates the fair market value of used cars. Powered by a hyperparameter-tuned **Gradient Boosting Regressor**, the model fits 13 critical vehicle dimensions to historical sales data to make accurate price predictions.

---

## 📅 Dataset Source & Details

The model was trained on the popular **Vehicle Dataset from CarDekho**, sourced from Kaggle:
* **Dataset Link:** [Kaggle CarDekho Vehicle Dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

### Dataset Overview:
The original dataset contains sales details of used cars listed on Cardekho.com. After removing duplicates and handling missing values, our final cleaned dataset contains **6,705 clean records** with the following features:

| Feature | Type | Description |
| :--- | :--- | :--- |
| **company** | Categorical | Manufacturer brand of the vehicle (e.g., Maruti, Honda, Audi) |
| **year** | Numerical | Year the car was manufactured (ranging from 1994 to 2020) |
| **selling_price** | Numerical (Target) | Price at which the car was sold (in INR) |
| **km_driven** | Numerical | Distance covered by the car in kilometers |
| **fuel** | Categorical | Fuel type (Diesel, Petrol, CNG, LPG) |
| **seller_type** | Categorical | Type of seller (Individual, Dealer, Trustmark Dealer) |
| **transmission** | Categorical | Gearbox type (Manual, Automatic) |
| **owner** | Categorical (Ordinal) | Ownership status (First, Second, Third, Fourth Owner) |
| **mileage** | Numerical | Fuel efficiency of the car (in km/l or km/kg) |
| **engine** | Numerical | Displacement capacity of the engine (in CC) |
| **max_power** | Numerical | Maximum engine output (in BHP) |
| **seats** | Numerical | Total seating capacity (2.0 to 10.0) |
| **torque** | Numerical | Rotational force output of the engine (in Nm) |
| **torque_rpm** | Numerical | Engine speed at which maximum torque is achieved (in RPM) |

---

## 📊 Model Performance & Evaluation

We evaluated **10 different regression models** and tuned their hyperparameters using `RandomizedSearchCV`. The performance comparison on the test set is shown below:

| Model | Test $R^2$ Score | Root Mean Squared Error (RMSE) | Mean Absolute Error (MAE) |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor (Best Model)** | **92.62%** | **₹112,842** | **₹66,762** |
| XGBoost Regressor | 92.43% | ₹114,268 | ₹67,920 |
| Random Forest Regressor | 92.30% | ₹115,230 | ₹70,147 |
| K-Neighbors Regressor | 88.28% | ₹142,186 | ₹81,894 |
| Ridge Regression | 73.66% | ₹213,128 | ₹132,539 |
| Lasso Regression | 73.15% | ₹215,181 | ₹131,663 |
| Linear Regression | 73.14% | ₹215,241 | ₹131,716 |
| AdaBoost Regressor | 72.88% | ₹216,265 | ₹164,281 |
| Support Vector Regressor (SVR) | 52.49% | ₹286,254 | ₹142,085 |
| Decision Tree Regressor | 51.00% | ₹290,710 | ₹168,116 |

### Best Parameters for the Gradient Boosting Regressor:
* `n_estimators`: 1000
* `max_depth`: 5
* `min_samples_split`: 8
* `max_features`: 'sqrt'
* `loss`: 'huber'

---

## 🛠️ Data Cleaning & Feature Engineering

Before training, the raw dataset underwent rigorous preprocessing:
1. **Numeric Extraction**: Extracted clean numerical values from columns containing text, such as `mileage` (removed `kmpl`/`km/kg`), `engine` (removed `CC`), and `max_power` (removed `bhp`).
2. **Torque Standardization**: 
   * Parsed irregular torque strings containing diverse notations (e.g., `250Nm@ 1500-2500rpm`, `12.7@ 2700kgm`).
   * Cleaned unit formats and converted metric torque (`kgm`) to Newton-meters (`Nm`) by multiplying by `9.8`.
   * Extracted the starting RPM value from ranges.
3. **Brand Extraction**: Extracted the manufacturer `company` name by splitting the raw `name` field (e.g., `Maruti Swift Dzire` -> `Maruti`).
4. **Encoding & Scaling Pipeline**:
   * Organized a `ColumnTransformer` pipeline.
   * Applied `OneHotEncoder(drop='first', handle_unknown='ignore')` to nominal features (`fuel`, `seller_type`, `transmission`, `company`).
   * Applied `OrdinalEncoder` to `owner` based on ownership progression.
   * Applied `StandardScaler` to all numerical features to normalize inputs and improve gradient convergence.

---

## 📂 Project Structure

```text
├── Models/
│   ├── model.pkl               # Pickled Gradient Boosting Regressor
│   └── preprocessor.pkl        # Pickled preprocessing ColumnTransformer
├── Notebooks/
│   ├── Car details.csv          # Raw Dataset from CarDekho
│   ├── Cleaned_Car_Data.csv     # Preprocessed Dataset 
│   ├── Data_Cleaning.ipynb      # Step-by-Step Data Parsing & Cleaning
│   ├── EDA_FE_Data_Visualization.ipynb # Visualizations and correlation analysis
│   └── Model_Training.ipynb     # Model training, hyperparameter tuning & evaluation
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
* **Glassmorphic Design**: Sleek dark-mode interface utilizing modern card layouts and clean typography.
* **Smart Parameter Suggestions**: Predicts output dynamically as values are typed or adjusted via interactive sliders.
* **Indian Valuations (INR)**: Displays the estimated price formatted in Lakhs (e.g., `₹5.42 Lakhs`) or standard Indian numbering conventions.
* **Valuation Sidebar Info**: Includes model accuracy scores and Mean Absolute Error thresholds for transparent predictions.
