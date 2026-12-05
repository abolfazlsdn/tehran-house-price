# Tehran House Price Prediction (Machine Learning)

A Python-based Machine Learning regression pipeline designed to predict residential property prices in Tehran based on key real-estate features such as area, district (zone), number of bedrooms, building age, and essential amenities (parking, elevator, storage).

## Features
- **Realistic Tehran Housing Data Simulator:** Generates synthetic real-estate listings reflecting Tehran's 22 districts, realistic price-per-square-meter distributions (in Million Tomans), and amenity premiums.
- **End-to-End ML Pipeline:** Uses `scikit-learn` (`ColumnTransformer`, `OneHotEncoder`, `RandomForestRegressor`, and `GradientBoostingRegressor`) to train and evaluate predictive models.
- **Performance Metrics & Visualization:** Computes $R^2$ Score, Mean Absolute Error (MAE), and generates a scatter plot comparing actual vs. predicted prices.

## Installation & Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/tehran-house-price-predictor.git
   cd tehran-house-price-predictor
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the prediction model:
   ```bash
   python price_predictor.py
   ```
