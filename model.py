import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
import joblib

# --- sample data ---
data = {
    "transport_km": [5, 10, 20, 30, 50],
    "electricity_units": [2, 5, 7, 9, 12],
    "meat_meals_per_week": [1, 3, 5, 7, 10],
    "carbon_output": [2.5, 5.2, 8.0, 10.5, 15.0]
}
df = pd.DataFrame(data)

X = df[["transport_km", "electricity_units", "meat_meals_per_week"]]
y = df["carbon_output"]

# --- grid search to tune parameters ---
params = {"fit_intercept": [True, False], "copy_X": [True, False]}
grid = GridSearchCV(LinearRegression(), params, cv=3)
grid.fit(X, y)

best_model = grid.best_estimator_
joblib.dump(best_model, "carbon_model.pkl")

print("✅ Model trained and saved successfully!")

# (optional) print model coefficients and intercept for verification
print("Model coefficients:", best_model.coef_)
print("Model intercept:", best_model.intercept_)
    