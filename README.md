# 🚦 Smart Traffic Signal Optimization System

An end-to-end **machine learning–powered traffic management system** that predicts traffic congestion and recommends **adaptive signal timings** in real time using historical traffic patterns, weather conditions, and temporal features.

Built with **Python, scikit-learn, and Streamlit**.

---

## 📌 Problem Statement

Urban traffic congestion leads to:
- increased travel time  
- fuel wastage  
- higher emissions  
- inefficient fixed-time traffic signals  

Traditional traffic lights do not adapt dynamically to changing traffic conditions.

**Goal:**  
Build a system that:
1. Predicts traffic volume accurately  
2. Classifies congestion level  
3. Dynamically recommends traffic signal timings  

---

## 🧠 Solution Overview

This project uses **supervised machine learning** to predict traffic volume and then applies **rule-based optimization logic** to recommend green/red signal durations.

### High-level flow:
User Inputs  
↓  
Feature Engineering  
↓  
ML Model Prediction (Traffic Volume)  
↓  
Congestion Classification  
↓  
Signal Timing Optimization  
↓  
Streamlit Dashboard Output


---

## 📊 Dataset Description

The dataset is derived from historical traffic and weather data.

### Target Variable
- **`traffic_volume`** – Number of vehicles passing per hour

### Key Features
- **Weather**: temperature, rain, snow, cloud coverage  
- **Time**: hour, day, month, year  
- **Calendar flags**: weekend, holiday, peak hour  
- **Lag features**: traffic 1h, 3h, 24h ago  
- **Rolling averages**: short-term and daily traffic trends  
- **One-hot encoded weather conditions**

> ⚠️ Weather is **manually one-hot encoded (Option A)** to ensure consistent inference without pipelines.

---

## 🧪 Feature Engineering

The following features were engineered to improve prediction accuracy:

- `is_peak_hour` → captures rush hours  
- `is_weekend` → weekday vs weekend behavior  
- `is_rain` → simplified rain indicator  
- `lag_1h`, `lag_3h`, `lag_24h` → short & long-term trends  
- `roll_mean_3h`, `roll_mean_24h` → smoothed traffic behavior  

---

## 🤖 Machine Learning Model

- **Model Used:** Random Forest Regressor  
- **Why Random Forest?**
  - Handles non-linear relationships
  - Robust to noise
  - Performs well with mixed feature types
  - Minimal preprocessing required

### Model Performance (Validation)
- **R² Score:** ~0.99  
- **MAE:** Low (accurate average prediction)  
- **RMSE:** Penalizes peak-hour errors effectively  

---

## 🚦 Signal Optimization Logic

After predicting traffic volume, congestion is classified:

| Traffic Volume | Congestion Level |
|----------------|------------------|
| Low            | Low              |
| Medium         | Medium           |
| High           | High             |

### Signal Timing Rules
- **Low congestion** → shorter green time  
- **Medium congestion** → default timing  
- **High congestion** → extended green time  
- **Peak hours** → additional green buffer  

This combines **ML predictions + domain logic**.

---

## 🖥️ Web Application (Streamlit)

### Key Features
- Interactive sidebar inputs
- Real-time prediction
- Congestion classification
- Adaptive signal timing recommendation
- Traffic trend visualization
- Feature importance explanation

### UI Highlights
- Dark themed dashboard
- Clear separation of inputs and outputs
- Human-readable explanations
- Production-style layout

---

## 🛠️ Tech Stack

- **Python 3**
- **Pandas / NumPy**
- **scikit-learn**
- **Streamlit**
- **Joblib**

---

## 📁 Project Structure

traffic_app/  
│  
├── app.py # Streamlit application  
├── model.pkl # Trained Random Forest model  
├── thresholds.pkl # Congestion thresholds  
├── main.ipynb # Model training & experimentation  
├── README.md # Project documentation
├── main.ipynb # applies ML and Feature extraction
├── Metro_Interstate_Traffic_Volume_test.csv # dataset for testing
├── Metro_Interstate_Traffic_Volume_train.csv # dataset for training
 # Link for dataset : https://www.kaggle.com/code/ziad14/metro-interstate-traffic-volume/input (any update to dataset is Owner side, refer to original dataset or use the given one)

---

## ▶️ How to Run the App

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run Streamlit
```
streamlit run app.py
```
4. Open Browser at:
```
http://localhost:8501
```

## 🧩 Design Decisions (Important)

### Why no pipeline at inference?

- Model trained on **fully processed numeric features**
    
- Ensures strict schema matching
    
- Avoids runtime encoding errors
    
- Easier deployment

## 📈 Future Enhancements

- Real-time sensor data integration
    
- Multi-junction coordination
    
- Reinforcement learning for signal control
    
- Cloud deployment
    
- API-based inference

## 🎯 Key Takeaways

- Demonstrates **end-to-end ML deployment**
    
- Handles real-world issues like feature mismatch
    
- Combines **ML + decision logic**
    
- Production-ready Streamlit dashboard

## 👨‍💻 Author

**Anurag**  **Tiwari**
Data Science & Machine Learning Enthusiast