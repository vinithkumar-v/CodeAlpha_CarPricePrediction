# 🚗 AutoValue AI – Used Car Price Prediction

### Machine Learning-Based Intelligent Vehicle Valuation

AutoValue AI is a machine learning web application designed to estimate the resale price of used cars based on their specifications. It combines predictive analytics and interactive visualizations to help users understand used-car pricing patterns.

---

## 📌 Project Overview

The project uses a dataset of **301 used-car records** to train and evaluate a machine learning regression model.

Users can enter vehicle specifications and obtain an estimated resale price through an interactive Streamlit application.

The project also provides visual analytics to explore relationships between vehicle characteristics and selling prices.

**Important:** Predictions, statistical insights, and visualizations are based on the 301-car dataset used in this project. The results may not represent the entire used-car market.

---

## 🎯 Objectives

- Develop a machine learning model for used-car resale price prediction.
- Analyze factors influencing used-car selling prices.
- Visualize price relationships and distributions.
- Build an interactive and user-friendly web application.
- Demonstrate the practical application of regression and data visualization.

---

## 📂 Dataset Description

The project uses a **used-car dataset containing 301 records**.

Each record represents a used vehicle with its specifications and selling price.

### Dataset Features

| Feature | Description |
|---|---|
| Car_Name | Name or model of the vehicle |
| Year | Manufacturing year |
| Selling_Price | Selling price of the used vehicle, in lakhs |
| Present_Price | Current showroom price, in lakhs |
| Driven_kms | Total kilometers driven |
| Fuel_Type | Petrol, Diesel, or CNG |
| Selling_type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Owner | Number of previous owners |

### Dataset Usage

- Total records: **301 cars**
- Machine learning task: Regression
- Target variable: `Selling_Price`
- Input variables: Vehicle specifications and related attributes
- Dataset split and model evaluation: Defined in the training script

All project analytics and price-distribution graphs are generated using the available dataset records.

---

## 🤖 Machine Learning

AutoValue AI uses a trained regression model to estimate the resale value of a vehicle.

The model is saved using Joblib and loaded by the Streamlit application.

### Prediction Workflow

1. User selects a car model.
2. User provides vehicle specifications.
3. Input data is passed to the trained model.
4. The model predicts the estimated resale price.
5. The predicted price is displayed in lakhs.

The model's actual performance depends on the training process, dataset characteristics, and selected algorithm.

---

## 📊 Data Visualization

The application provides four major analytics visualizations.

### 1. Feature Correlation Heatmap
Displays correlations between numerical and encoded categorical features.

### 2. Four-Panel Scatter Plot
Explores selling price relationships with:
- Present showroom price
- Kilometers driven
- Vehicle age
- Previous owners

### 3. Fuel Type Distribution
Shows the distribution and proportion of Petrol, Diesel, and CNG vehicles in the dataset.

### 4. Selling Price Distribution
Displays the number and percentage of vehicles across different selling-price ranges:
- ₹0–1 lakh
- ₹1–2 lakhs
- ₹2–3 lakhs
- ₹3–4 lakhs
- ₹4–5 lakhs
- Above ₹5 lakhs

These visualizations help understand the patterns present in the 301-record dataset.

---

## ✨ Features

- Machine learning-based used-car price prediction
- Searchable car model selection
- Vehicle specification inputs
- Optional vehicle image preview
- Estimated resale price display
- Correlation heatmap
- Four-panel scatter plot
- Fuel type distribution
- Selling price range analytics
- Interactive Streamlit interface
- Dark-themed dashboard

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib
- Pillow

---

## 📁 Project Structure

```text
CodeAlpha_CarPricePrediction/
│
├── app.py
├── train_model.py
├── car_price_model.pkl
├── model_info.pkl
├── car data.csv/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vinithkumar-v/CodeAlpha_CarPricePrediction.git
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_CarPricePrediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📈 Project Outcomes

- Developed an interactive used-car price estimation application.
- Applied machine learning regression to vehicle valuation.
- Explored relationships between vehicle specifications and resale prices.
- Analyzed fuel categories and selling-price ranges.
- Created an interactive dashboard using Streamlit.
- Practiced data preprocessing, model integration, and visualization.

---

## ⚠️ Limitations

- The dataset contains only 301 vehicle records.
- Results may not generalize to all regions or current market conditions.
- Vehicle condition, accident history, service records, and local demand are not fully represented.
- Predictions are estimates and should not be considered guaranteed market prices.
- Model performance depends on the quality and representativeness of the dataset.

---

## 🔮 Future Enhancements

- Expand the dataset with more vehicles and updated market prices.
- Integrate real-time market data.
- Improve model performance through algorithm comparison and hyperparameter tuning.
- Add location-based price estimation.
- Include vehicle condition and service history.
- Deploy the application online.

---

## 👨‍💻 Author

**Vinith Kumar V**

Data Science Student

---

## 🎓 Internship

Developed as part of the **CodeAlpha Data Science Internship**.

---

## 📜 Disclaimer

This project is intended for educational and demonstration purposes. Price predictions are estimates derived from the dataset and machine learning model, and actual resale prices may vary.

## 📸 Project Dashboard

![AutoValue AI Dashboard](screenshots/dashboard.png)
