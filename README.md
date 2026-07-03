# project-2
# 📦 Supply Chain Demand Forecasting using Machine Learning

An end-to-end Machine Learning project that predicts future product demand using historical sales data. This project demonstrates data preprocessing, feature engineering, model training, forecasting, visualization, and deployment-ready workflow.


## 🚀 Project Overview

Efficient demand forecasting is critical for inventory management and supply chain optimization. This project predicts future sales using historical sales records and machine learning techniques, helping businesses reduce stock shortages and overstocking.


## 🎯 Objectives

- Predict future product demand
- Improve inventory planning
- Reduce stockouts and excess inventory
- Analyze historical sales trends
- Build an end-to-end ML pipeline

---

## 📊 Dataset

The dataset contains daily sales records.

| Column | Description |
|---------|-------------|
| date | Sales date |
| sales | Daily sales |

The project also creates advanced engineered features such as:

- Lag Features
- Rolling Mean
- Rolling Standard Deviation
- Rolling Maximum
- Rolling Minimum
- Exponential Moving Average (EMA)
- Calendar Features
- Cyclical Features

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit (Dashboard)

---

## 📂 Project Structure

```
Supply_Chain_Demand_Forecasting/
│
├── app.py
├── feature_engineering.py
├── train_model.py
├── predict.py
├── evaluate_model.py
│
├── sales.csv
├── sales_features.csv
├── sales_predictions.csv
├── future_forecast.csv
│
├── demand_forecasting_model.pkl
├── feature_importance.csv
│
├── prediction_plot.png
├── forecast_plot.png
├── actual_vs_predicted.png
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ⚙️ Machine Learning Workflow

### 1️⃣ Data Collection

- Load historical sales dataset

### 2️⃣ Data Preprocessing

- Missing value handling
- Date conversion
- Sorting by time

### 3️⃣ Feature Engineering

Created more than 30 predictive features including:

- Lag Features
- Rolling Statistics
- Calendar Features
- Cyclic Encoding
- EMA

### 4️⃣ Model Training

Random Forest Regressor

### 5️⃣ Model Evaluation

Performance Metrics:

- RMSE
- MAE
- MAPE
- R² Score

### 6️⃣ Prediction

Predict future demand based on historical trends.

---

## 📈 Sample Output

Model predicts future demand and generates:

- Sales Predictions
- Future Forecast
- Feature Importance
- Performance Metrics
- Forecast Visualization

---

## 📊 Visualizations

- Actual vs Predicted Sales
- Future Sales Forecast
- Feature Importance

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Supply-Chain-Demand-Forecasting.git
```

Go to project directory

```bash
cd Supply-Chain-Demand-Forecasting
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Feature Engineering

```bash
python feature_engineering.py
```

---

## ▶️ Train Model

```bash
python train_model.py
```

---

## ▶️ Predict

```bash
python predict.py
```

---

## ▶️ Evaluate

```bash
python evaluate_model.py
```

---

## ▶️ Run Dashboard

```bash
streamlit run app.py
```

---

## 📌 Results

✔ Accurate demand prediction

✔ Automated feature engineering

✔ Time-series forecasting

✔ Inventory planning support

✔ Interactive visualization

---

## 🔮 Future Improvements

- XGBoost
- LightGBM
- LSTM Forecasting
- Prophet Forecasting
- Multi-store Forecasting
- Product-wise Forecasting
- Cloud Deployment
- Real-time Prediction API

---

## 💼 Resume Highlights

- Developed an end-to-end Supply Chain Demand Forecasting system using Machine Learning.
- Engineered advanced time-series features including lag variables, rolling statistics, and exponential moving averages.
- Built a Random Forest Regression model for demand prediction.
- Evaluated model performance using RMSE, MAE, MAPE, and R².
- Developed an interactive Streamlit dashboard for forecasting and visualization.

---

## 👩‍💻 Author

Princy Dewangan

G
⭐ If you found this project useful, consider giving it a Star!
