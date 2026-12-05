import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


class TehranHousingPredictor:
    def __init__(self):
        self.model_pipeline = None

    def generate_tehran_dataset(self, n_samples=1000):
        """Generates realistic synthetic housing data across key Tehran districts."""
        np.random.seed(42)

        # Base price per sqm (in Million Tomans) by district tier
        district_base_prices = {
            'District 1 (Niavaran/Tajrish)': 240,
            'District 2 (Saadat Abad/Shahrak Gharb)': 195,
            'District 3 (Vanak/Jordan)': 205,
            'District 5 (Punak/Janat Abad)': 125,
            'District 6 (Yousef Abad/Amir Abad)': 145,
            'District 8 (Narmak/Tehranpars)': 95,
            'District 10 (Salsabil/Azadi)': 72,
            'District 22 (Chitgar)': 115
        }

        districts = np.random.choice(list(district_base_prices.keys()), size=n_samples)
        areas = np.random.randint(45, 260, size=n_samples)
        rooms = np.clip((areas // 45), 1, 4)
        age = np.random.randint(0, 25, size=n_samples)
        has_parking = np.random.choice([0, 1], size=n_samples, p=[0.2, 0.8])
        has_elevator = np.random.choice([0, 1], size=n_samples, p=[0.25, 0.75])
        has_warehouse = np.random.choice([0, 1], size=n_samples, p=[0.15, 0.85])

        prices_million_toman = []
        for i in range(n_samples):
            base_ppm = district_base_prices[districts[i]]
            # Adjust price per sqm based on age and amenities
            ppm = base_ppm * (1 - 0.012 * age[i])
            ppm += has_parking[i] * 12
            ppm += has_elevator[i] * 8
            ppm += has_warehouse[i] * 4
            # Add market noise
            ppm *= np.random.normal(1.0, 0.06)
            total_price = round(ppm * areas[i], 1)
            prices_million_toman.append(total_price)

        return pd.DataFrame({
            'District': districts,
            'Area_sqm': areas,
            'Rooms': rooms,
            'Building_Age': age,
            'Parking': has_parking,
            'Elevator': has_elevator,
            'Warehouse': has_warehouse,
            'Price_Million_Toman': prices_million_toman
        })

    def train(self, df):
        """Builds preprocessing pipeline and trains Random Forest Regressor."""
        X = df.drop(columns=['Price_Million_Toman'])
        y = df['Price_Million_Toman']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        categorical_features = ['District']
        numeric_features = ['Area_sqm', 'Rooms', 'Building_Age', 'Parking', 'Elevator', 'Warehouse']

        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
                ('num', StandardScaler(), numeric_features)
            ]
        )

        self.model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=150, random_state=42))
        ])

        self.model_pipeline.fit(X_train, y_train)
        y_pred = self.model_pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        return X_test, y_test, y_pred, mae, r2

    def predict_single_house(self, district, area, rooms, age, parking=1, elevator=1, warehouse=1):
        """Predicts price for a custom house configuration."""
        sample = pd.DataFrame([{
            'District': district,
            'Area_sqm': area,
            'Rooms': rooms,
            'Building_Age': age,
            'Parking': parking,
            'Elevator': elevator,
            'Warehouse': warehouse
        }])
        predicted_price = self.model_pipeline.predict(sample)[0]
        return round(predicted_price, 1)


def main():
    predictor = TehranHousingPredictor()
    df = predictor.generate_tehran_dataset(n_samples=1200)

    X_test, y_test, y_pred, mae, r2 = predictor.train(df)

    print("=== Tehran House Price Prediction Model ===")
    print(f"R2 Accuracy Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:,.1f} Million Tomans\n")

    # Example prediction: 110 sqm apartment in District 5, 2 rooms, 3 years old, full amenities
    sample_price = predictor.predict_single_house(
        district='District 5 (Punak/Janat Abad)',
        area=110,
        rooms=2,
        age=3,
        parking=1,
        elevator=1,
        warehouse=1
    )
    print(f"Sample Prediction (110m, District 5, 3 yrs old): {sample_price:,.1f} Million Tomans ({sample_price/1000:.2f} Billion Tomans)")

    # Plot Actual vs Predicted Prices
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='#2980b9', edgecolors='k', s=40)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Ideal Prediction')
    plt.title(f'Tehran Housing Price Prediction (R2 = {r2:.2f})')
    plt.xlabel('Actual Price (Million Tomans)')
    plt.ylabel('Predicted Price (Million Tomans)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("tehran_price_prediction.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
