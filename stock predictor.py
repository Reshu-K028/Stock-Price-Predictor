import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Download stock data
data = yf.download("AAPL", start="2020-01-01", end="2024-01-01")

# Select features
data = data[['Open', 'High', 'Low', 'Volume', 'Close']]

# Features and target
X = data[['Open', 'High', 'Low', 'Volume']]
y = data['Close']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Squared Error:", mse)
print("R² Score:", r2)

# Compare Actual vs Predicted
results = pd.DataFrame({
    'Actual': y_test.to_numpy().flatten(),
    'Predicted': np.array(predictions).flatten()
})

print(results.head())

# Plot
plt.figure(figsize=(10,5))
plt.plot(results['Actual'].values[:100], label='Actual')
plt.plot(results['Predicted'].values[:100], label='Predicted')
plt.title("Stock Price Prediction")
plt.xlabel("Samples")
plt.ylabel("Price")
plt.legend()
plt.show()