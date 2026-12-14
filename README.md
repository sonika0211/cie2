# Simple house price prediction

This example trains a linear regression model to estimate a house price from
its size in square feet, number of bedrooms, and number of bathrooms.

The small training dataset is illustrative, not real market data. Predictions
are only meaningful as a demonstration; use a representative local housing
dataset for real estimates.

## Run

```powershell
python -m pip install -r requirements.txt
python house_price_model.py
```

To make a prediction in your own Python code:

```python
from house_price_model import predict_price, train_model

model = train_model()
price = predict_price(model, size_sqft=1800, bedrooms=3, bathrooms=2)
print(f"${price:,.0f}")
```
