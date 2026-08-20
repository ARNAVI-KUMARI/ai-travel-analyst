# ✈️ AI Travel Analyst - Flight Price Insights

## Project Overview
This project analyzes flight pricing factors and builds a Machine Learning regression model to predict ticket costs based on airline, stops, route distance, and travel class.

## Problem Statement
Flight prices fluctuate significantly due to multiple underlying factors. This tool helps identify key price drivers and provides data-backed insights for travelers.

## Dataset
- Mandatory recruitment dataset (`flight_pricing_dataset.csv`).

## Methodology
1. **Data Preprocessing:** Handled missing values, formatted currency strings into numerical values, and encoded categorical variables using One-Hot Encoding.
2. **Exploratory Data Analysis (EDA):** Generated boxplots, bar charts, and distribution plots to uncover price patterns.
3. **Machine Learning:** Trained a `RandomForestRegressor` model to predict prices and evaluate feature importance.
4. **Web Interface:** Built an interactive dashboard using Streamlit.

## Technologies Used
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-Learn
- Streamlit

## Results
- Model: Random Forest Regressor
- Primary Price Drivers: Travel Class, Airline, Route Distance, Total Stops[cite: 1].

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run EDA script: `python 01_eda.py`
3. Run ML model: `python 02_model.py`
4. Launch dashboard: `streamlit run app.py`

---

## License
This project is open-source and available under the [MIT License](LICENSE). Feel free to fork, modify, and use it for your own directory cleanup needs

---

<p align="center">
   <b>Built by a curious mess</b><br>
  <sub>Laziness is the mother of automation.</sub>
</p>
