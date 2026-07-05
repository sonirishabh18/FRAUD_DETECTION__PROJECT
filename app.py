from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

fraud_model = pickle.load(open("models/fraud_model.pkl", "rb"))
fraud_scaler = pickle.load(open("models/fraud_scaler.pkl", "rb"))

transaction_encoder = pickle.load(open("models/transaction_encoder.pkl", "rb"))
location_encoder = pickle.load(open("models/location_encoder.pkl", "rb"))
device_encoder = pickle.load(open("models/device_encoder.pkl", "rb"))
time_encoder = pickle.load(open("models/time_encoder.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/fraud")
def fraud():
    return render_template("fraud.html")

@app.route("/predict_fraud", methods=["POST"])
def predict_fraud():

    transaction_id = float(request.form["transactionid"])
    customer_id = float(request.form["customerid"])
    amount = float(request.form["amount"])

    transaction_type = request.form["transactiontype"]
    location = request.form["location"]
    device = request.form["devicetype"]
    time = request.form["timeofday"]

    previous_fraud = float(request.form["previousfraud"])
    speed = float(request.form["transactionspeed"])

    transaction_type = transaction_encoder.transform([transaction_type])[0]
    location = location_encoder.transform([location])[0]
    device = device_encoder.transform([device])[0]
    time = time_encoder.transform([time])[0]

    data = np.array([[
        transaction_id,
        customer_id,
        amount,
        transaction_type,
        location,
        device,
        time,
        previous_fraud,
        speed
    ]])

    data = fraud_scaler.transform(data)

    prediction = fraud_model.predict(data)

    if prediction[0] == 1:
        result = "⚠ Fraud Transaction Detected"
    else:
        result = "✅ Genuine Transaction"

    return render_template("fraud.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)