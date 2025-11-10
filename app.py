from flask import Flask, render_template, request
import joblib
import numpy as np
import traceback
import os

# Optional imports
try:
    from pymongo import MongoClient
except Exception:
    MongoClient = None

try:
    import plotly.graph_objs as go
    import plotly.io as pio
except Exception:
    go = None
    pio = None

app = Flask(__name__)

MODEL_PATH = "carbon_model.pkl"

def train_fallback_model(save_path=None):
    """Train a small fallback Linear Regression model"""
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    data = {
        "transport_km": [5, 10, 20, 30, 50],
        "electricity_units": [2, 5, 7, 9, 12],
        "waste_kg": [1, 3, 5, 7, 10],
        "carbon_output": [2.5, 5.2, 8.0, 10.5, 15.0]
    }
    df = pd.DataFrame(data)
    X = df[["transport_km", "electricity_units", "waste_kg"]]
    y = df["carbon_output"]
    model = LinearRegression()
    model.fit(X, y)
    if save_path:
        try:
            joblib.dump(model, save_path)
            print(f"Saved fallback model to {save_path}")
        except Exception as e:
            print("Could not save fallback model:", e)
    return model

# Load model or train fallback
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print("Loaded model from", MODEL_PATH)
    except Exception:
        print("Failed to load model — training fallback...")
        model = train_fallback_model(MODEL_PATH)
else:
    print(f"{MODEL_PATH} not found — training fallback...")
    model = train_fallback_model(MODEL_PATH)

# MongoDB setup (optional)
records = None
if MongoClient:
    try:
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=2000)
        db = client["carbon_app"]
        records = db["footprints"]
        client.server_info()  # test connection
        print("Connected to MongoDB")
    except Exception as e:
        print("MongoDB not available:", e)
        records = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        transport = float(request.form.get("transport", 0))
        electricity = float(request.form.get("electricity", 0))
        waste = float(request.form.get("waste", 0))
        user_type = request.form.get("userType", "individual")
        offset_type = request.form.get("offsetType", "none")
        offset_amount = float(request.form.get("offsetAmount", 0))

        # Ensure non-negative
        if transport < 0 or electricity < 0 or waste < 0 or offset_amount < 0:
            return render_template("index.html", result="Please enter non-negative values.", advice="")

        # AI prediction
        X = np.array([[transport, electricity, waste]])
        footprint = round(float(model.predict(X)[0]), 2)

        # Recommendation logic
        if footprint < 5:
            advice = "Low footprint — maintain sustainable habits!"
        elif footprint < 10:
            advice = "Moderate footprint — reduce usage or offset!"
        else:
            advice = "High footprint — adopt renewable energy & offset!"

        # Calculate effective offset
        offset_effect = 0
        if offset_type == "trees":
            offset_effect = offset_amount * 0.5  # kg CO2 per tree
        elif offset_type == "credits":
            offset_effect = offset_amount  # directly in kg CO2
        elif offset_type == "renewables":
            offset_effect = offset_amount * 0.8  # contribution effect

        net_footprint = round(footprint - offset_effect, 2)
        offset_msg = f"After offsets, net footprint: {net_footprint} kg CO₂/day" if offset_effect > 0 else "No offsets applied."

        # Save to MongoDB
        if records:
            try:
                records.insert_one({
                    "transport": transport,
                    "electricity": electricity,
                    "waste": waste,
                    "user_type": user_type,
                    "offset_type": offset_type,
                    "offset_amount": offset_amount,
                    "footprint": footprint,
                    "net_footprint": net_footprint
                })
            except Exception as e:
                print("Failed saving record to MongoDB:", e)

        return render_template("index.html", result=f"{footprint} kg CO₂/day", advice=advice, offset=offset_msg)
    except ValueError:
        return render_template("index.html", result="Invalid input — numbers only.", advice="")
    except Exception as e:
        print("Prediction error:", e)
        traceback.print_exc()
        return render_template("index.html", result="An error occurred - check console.", advice=str(e))

@app.route("/dashboard")
def dashboard():
    try:
        if records:
            data = list(records.find({}, {"_id": 0}))
        else:
            data = []

        # Fallback values
        categories = ["Transport (km)", "Electricity (units)", "Waste (kg)"]
        if not data:
            values = [10, 5, 3]
            offsets = [0]
        else:
            values = [
                float(np.mean([d.get("transport", 0) for d in data])),
                float(np.mean([d.get("electricity", 0) for d in data])),
                float(np.mean([d.get("waste", 0) for d in data]))
            ]
            offsets = [float(np.mean([d.get("net_footprint", 0) for d in data]))]

        if go and pio:
            fig = go.Figure([
                go.Bar(x=categories, y=values, name="Average Input"),
                go.Bar(x=["Net Footprint"], y=offsets, name="Net Footprint After Offsets")
            ])
            fig.update_layout(title="Average Inputs & Net Footprint", template="plotly_white")
            chart_html = pio.to_html(fig, full_html=False)
        else:
            chart_html = "<p>Plotly not installed — cannot show chart.</p>"

        return render_template("dashboard.html", chart=chart_html)
    except Exception as e:
        print("Dashboard error:", e)
        traceback.print_exc()
        return render_template("dashboard.html", chart="<p>Error building dashboard.</p>")

if __name__ == "__main__":
    app.run(debug=True)
