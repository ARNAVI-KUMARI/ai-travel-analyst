import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load dataset & clean column name spaces
df = pd.read_csv('flight_pricing_dataset.csv').dropna()
df.columns = df.columns.str.strip()

# 2. Identify price column and force convert to numbers
price_col = [c for c in df.columns if 'price' in c.lower()][0]
df[price_col] = pd.to_numeric(
    df[price_col].astype(str).str.replace(',', ''), errors='coerce'
)
df = df.dropna(subset=[price_col])

# 3. Take 3,000 rows so it runs fast on 4GB RAM
df_sample = df.sample(n=3000, random_state=42)

# 4. Remove unique ID/timestamp columns not needed for basic ML
drop_cols = [
    c
    for c in ['Flight_ID', 'Departure_Date', 'Departure_Time', 'Arrival_Time']
    if c in df_sample.columns
]
df_sample = df_sample.drop(columns=drop_cols)

# 5. Separate Price (y) BEFORE encoding features (X)
y = df_sample[price_col]
X = df_sample.drop(columns=[price_col])

# 6. Encode category columns into numbers
X = pd.get_dummies(X, drop_first=True)

# 7. Split into Train (80%) and Test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train lightweight Random Forest model
print('Training Machine Learning Model...')
model = RandomForestRegressor(
    n_estimators=25, max_depth=8, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

# 9. Print Results
predictions = model.predict(X_test)
print('\n=== MODEL RESULTS ===')
print('R2 Accuracy Score:', round(r2_score(y_test, predictions), 4))
print(
    'Average Prediction Error (MAE): ₹',
    round(mean_absolute_error(y_test, predictions), 2),
)

print('\n=== TOP 5 PRICE DRIVERS ===')
importances = pd.Series(
    model.feature_importances_, index=X.columns
).sort_values(ascending=False)
print(importances.head(5))