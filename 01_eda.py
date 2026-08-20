import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 1. Load dataset & clean column names
df = pd.read_csv('flight_pricing_dataset.csv').dropna()
df.columns = df.columns.str.strip()

# Automatically identify key columns
price_col = [c for c in df.columns if 'price' in c.lower()][0]
airline_col = [c for c in df.columns if 'airline' in c.lower()][0]
stops_col = [c for c in df.columns if 'stop' in c.lower()][0]

# 2. FIX: Convert Price text (e.g., "Rs. 5,000") to clean numbers
df[price_col] = df[price_col].astype(str).str.replace(r'[^\d.]', '', regex=True)
df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
df = df.dropna(subset=[price_col])

# Take 1,000 sample rows for fast execution
df_sample = df.sample(n=1000, random_state=42)

print('Generating clean charts...')

# Plot 1: Airline vs Price Boxplot
plt.figure(figsize=(12, 6))
sns.boxplot(data=df_sample, x=airline_col, y=price_col)
plt.title('Flight Price Distribution by Airline')
plt.xlabel('Airline')
plt.ylabel('Price (₹)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('airline_vs_price.png', dpi=300)
plt.close()

# Plot 2: Total Stops vs Price Barplot
plt.figure(figsize=(8, 5))
sns.barplot(data=df_sample, x=stops_col, y=price_col, errorbar=None)
plt.title('Average Price Impact by Total Stops')
plt.xlabel('Total Stops')
plt.ylabel('Average Price (₹)')
plt.tight_layout()
plt.savefig('stops_vs_price.png', dpi=300)
plt.close()

# Plot 3: Price Distribution Histogram
plt.figure(figsize=(8, 5))
sns.histplot(df_sample[price_col], bins=30, kde=True)
plt.title('Overall Flight Price Distribution')
plt.xlabel('Price (₹)')
plt.ylabel('Flight Count')
plt.tight_layout()
plt.savefig('price_distribution.png', dpi=300)
plt.close()

print('Done! Refresh your image files in VS Code sidebar.')
