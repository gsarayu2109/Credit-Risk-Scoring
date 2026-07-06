from flask import Flask, render_template, request, redirect
import joblib
import sqlite3

app = Flask(__name__)

# Load ML Model
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/history")
def history():

    conn = sqlite3.connect("credit_history.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    data = cursor.fetchall()

    conn.close()

    return render_template("history.html", history=data)


@app.route("/predict", methods=["POST"])
def predict():

    # =============================
    # Read Inputs (12 Fields Only)
    # =============================

    features = [

        float(request.form["checking_status"]),
        float(request.form["duration"]),
        float(request.form["credit_history"]),
        float(request.form["purpose"]),
        float(request.form["credit_amount"]),
        float(request.form["savings"]),
        float(request.form["employment"]),
        float(request.form["age"]),
        float(request.form["housing"]),
        float(request.form["credits"]),
        float(request.form["job"]),
        float(request.form["foreign"])

    ]

    # Scale Features
    features = scaler.transform([features])

    # Prediction
    prediction = model.predict(features)[0]

    # Confidence Score
    confidence = max(model.predict_proba(features)[0]) * 100

    # Result
    if prediction == 1:

        result = "🟢 LOW CREDIT RISK"

        color = "#198754"

        risk = "Low"

        analysis = """
The applicant demonstrates a stable financial profile with a low probability of loan default.

The financial behaviour indicates that the applicant is suitable for standard credit approval.
"""

    else:

        result = "🔴 HIGH CREDIT RISK"

        color = "#dc3545"

        risk = "High"

        analysis = """
The applicant shows a higher probability of loan default.

Additional verification and manual review are recommended before approval.
"""

    # Save to Database
    conn = sqlite3.connect("credit_history.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (prediction, confidence, risk, analysis)
        VALUES (?, ?, ?, ?)
    """, (
        result,
        round(confidence, 1),
        risk,
        analysis
    ))

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        prediction=result,
        confidence=round(confidence, 1),
        risk=risk,
        analysis=analysis,
        color=color,
        model="Random Forest"
    )
@app.route("/delete/<int:id>")
def delete(id):

    conn = sqlite3.connect("credit_history.db")

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM predictions WHERE id=?",
        (id,)
    )

    conn.commit()

    conn.close()

    return redirect("/history")

if __name__ == "__main__":
    app.run(debug=True)