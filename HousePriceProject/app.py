from flask import Flask, render_template, request
import joblib
import pandas as pd
import google.generativeai as genai
import os

# ===============================
# Gemini Configuration
# ===============================
genai.configure(api_key="AIzaSyBSKI_SURYTuLWjncPoVdo1rX1Q-kJD5u0")   # 🔴 Replace this
model_ai = genai.GenerativeModel("gemini-2.5-flash")

# ===============================
# Flask App
# ===============================
app = Flask(__name__, static_folder='.', static_url_path='')

# Load trained ML model
model = joblib.load("house_price_model.pkl")

# Feature list (MUST match training order)
FEATURES = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
    'floors', 'waterfront', 'view', 'condition',
    'grade', 'sqft_above', 'sqft_basement',
    'yr_built', 'yr_renovated', 'zipcode',
    'lat', 'long', 'sqft_living15', 'sqft_lot15',
    'year', 'month', 'day'
]

# ===============================
# Home Route
# ===============================
@app.route("/")
def home():
    return render_template("index.html", features=FEATURES)

# ===============================
# Prediction Route
# ===============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = []

        for feature in FEATURES:
            value = request.form.get(feature)
            input_data.append(float(value))

        input_df = pd.DataFrame([input_data], columns=FEATURES)

        prediction = model.predict(input_df)[0]
        price_value = float(prediction)

        # ===============================
        # Gemini AI Suggestion
        # ===============================
        prompt = f"""
        A house has a predicted price of ${round(price_value,2)}.

        Give a short professional real estate suggestion:
        - If price is low → suggest good investment.
        - If price is medium → suggest balanced opportunity.
        - If price is high → suggest premium/luxury market.
        Keep it under 4 lines.
        """

        response = model_ai.generate_content(prompt)
        suggestion = response.text

        return render_template(
            "index.html",
            features=FEATURES,
            prediction=f"${round(price_value, 2)}",
            suggestion=suggestion
        )

    except Exception as e:
        return render_template(
            "index.html",
            features=FEATURES,
            prediction=f"Error: {str(e)}",
            suggestion=None
        )

# ===============================
# Run App
# ===============================
if __name__ == "__main__":
    app.run(debug=True)