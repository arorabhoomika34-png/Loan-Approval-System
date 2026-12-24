from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os
import sys

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_pkl(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        print(f"\n❌ Missing file: {filename}")
        print("Please run train_model.py first to generate the model files.")
        sys.exit(1)
    return joblib.load(path)

model          = load_pkl("loan_model.pkl")
scaler         = load_pkl("scaler.pkl")
columns        = load_pkl("columns.pkl")
label_encoders = load_pkl("label_encoders.pkl")

print("✅ All model files loaded successfully!")

@app.route("/")
def home():
    return "API Running 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    input_data = pd.DataFrame([data])

    for col in input_data.columns:
        if col in label_encoders:
            le = label_encoders[col]

            def safe_transform(x):
                if x in le.classes_:
                    return le.transform([x])[0]
                else:
                    return 0

            input_data[col] = input_data[col].apply(safe_transform)

    input_data   = input_data.reindex(columns=columns, fill_value=0)
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    prob       = model.predict_proba(input_scaled)[0][1] * 100
    result     = "Approved ✅" if prob >= 50 else "Rejected ❌"

    return jsonify({
        "prediction": result,
        "probability": round(prob, 2)
    })

if __name__ == "__main__":
    print("🚀 Starting LoanIQ Flask server at http://127.0.0.1:5000")
    app.run(debug=True)
