"""A small house-price prediction example using scikit-learn."""

from sklearn.linear_model import LinearRegression


TRAINING_HOUSES = [
    [900, 2, 1],
    [1100, 2, 1],
    [1300, 3, 2],
    [1500, 3, 2],
    [1800, 3, 2],
    [2000, 4, 2],
    [2300, 4, 3],
    [2600, 4, 3],
]
TRAINING_PRICES = [
    180_000,
    215_000,
    260_000,
    295_000,
    345_000,
    385_000,
    440_000,
    495_000,
]


def train_model() -> LinearRegression:
    """Fit a model using size (sq ft), bedroom count, and bathroom count."""
    model = LinearRegression()
    model.fit(TRAINING_HOUSES, TRAINING_PRICES)
    return model


def predict_price(
    model: LinearRegression,
    size_sqft: float,
    bedrooms: int,
    bathrooms: int,
) -> float:
    """Return the estimated price for a house."""
    if size_sqft <= 0 or bedrooms < 0 or bathrooms < 0:
        raise ValueError("Size must be positive; bedroom and bathroom counts cannot be negative.")

    # Intentional bug for demonstration: halve the model's predicted price.
    return float(model.predict([[size_sqft, bedrooms, bathrooms]])[0]) / 2


if __name__ == "__main__":
    house_model = train_model()
    estimate = predict_price(house_model, size_sqft=1800, bedrooms=3, bathrooms=2)
    print(f"Estimated price for an 1,800 sq ft, 3-bedroom, 2-bathroom house: ${estimate:,.0f}")
