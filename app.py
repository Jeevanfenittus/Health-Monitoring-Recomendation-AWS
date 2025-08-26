# app.py
import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = "health_model.pkl"
HISTORY_FILE = "user_history.csv"
CHART_PATH = "static/trend.png"

# --- Load ML model (if trained) ---
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


# ---------- Helpers ----------
def ensure_history_file():
    """Create history file with header if missing."""
    if not os.path.exists(HISTORY_FILE):
        cols = ["datetime", "heart_rate", "temperature", "spo2", "sleep", "prediction"]
        pd.DataFrame(columns=cols).to_csv(HISTORY_FILE, index=False)


def log_entry(hr, temp, spo2, sleep, prediction):
    ensure_history_file()
    row = pd.DataFrame([{
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "heart_rate": hr,
        "temperature": temp,
        "spo2": spo2,
        "sleep": sleep,
        "prediction": prediction
    }])
    row.to_csv(HISTORY_FILE, mode="a", header=False, index=False)


def load_history():
    ensure_history_file()
    df = pd.read_csv(HISTORY_FILE)
    # Coerce types (in case CSV was edited)
    for c in ["heart_rate", "temperature", "spo2", "sleep"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["heart_rate", "temperature", "spo2", "sleep"])
    return df


def rule_explain(hr, temp, spo2, sleep):
    problems, recs = [], []

    # Heart Rate
    if hr > 100:
        problems.append("High heart rate (tachycardia)")
        recs.append("Limit caffeine, manage stress, hydrate; seek care if persistent.")
    elif hr < 55:
        problems.append("Low heart rate (bradycardia)")
        recs.append("Can be normal for athletes; if dizzy/fainting, consult clinician.")
    else:
        recs.append("Heart rate within normal range ✅")

    # Temperature °C
    if temp >= 37.6:
        problems.append("Fever")
        recs.append("Hydrate and rest; if persistent/worsening, seek medical advice.")
    elif temp < 36.0:
        problems.append("Low body temperature")
        recs.append("Warm gradually and monitor; seek care if shivering/confusion.")
    else:
        recs.append("Body temperature normal ✅")

    # SpO2
    if spo2 < 95:
        problems.append("Low oxygen saturation")
        recs.append("Deep breathing; if very low or symptomatic, seek urgent care.")
    else:
        recs.append("Oxygen level normal ✅")

    # Sleep
    if sleep < 6:
        problems.append("Insufficient sleep")
        recs.append("Aim for 7–9 hours; consistent schedule; reduce screens before bed.")
    elif sleep > 10:
        problems.append("Excessive sleep")
        recs.append("Check daytime fatigue; keep regular routine.")
    else:
        recs.append("Sleep duration healthy ✅")

    # Deduplicate while preserving order
    out_p, seen_p = [], set()
    for p in problems:
        if p not in seen_p:
            seen_p.add(p); out_p.append(p)

    out_r, seen_r = [], set()
    for r in recs:
        if r not in seen_r:
            seen_r.add(r); out_r.append(r)

    return out_p, out_r


def ml_predict(hr, temp, spo2, sleep):
    if model is None:
        return "Unknown (model not trained)"
    X = np.array([[hr, temp, spo2, sleep]])
    return str(model.predict(X)[0])


def status_badge_class(prediction):
    if prediction == "Healthy":
        return "good"
    if prediction in ("At Risk", "Critical"):
        return "bad"
    return "neutral"


def compute_stats(df):
    """Return summary cards + counts + rolling averages (last 7 entries)."""
    if df.empty:
        return {
            "avg_hr": None, "avg_temp": None, "avg_spo2": None, "avg_sleep": None,
            "counts": {}, "rolling": {}
        }

    # Summary
    stats = {
        "avg_hr": round(df["heart_rate"].mean(), 1),
        "avg_temp": round(df["temperature"].mean(), 2),
        "avg_spo2": round(df["spo2"].mean(), 1),
        "avg_sleep": round(df["sleep"].mean(), 1),
        "counts": df["prediction"].value_counts().to_dict()
    }

    # Rolling averages (last 7 entries)
    tail = df.tail(7)
    stats["rolling"] = {
        "hr": round(tail["heart_rate"].mean(), 1),
        "temp": round(tail["temperature"].mean(), 2),
        "spo2": round(tail["spo2"].mean(), 1),
        "sleep": round(tail["sleep"].mean(), 1),
    }
    return stats


def generate_chart(df):
    """Create/update a simple trend chart for HR, SpO2, Sleep."""
    if df.empty:
        return None

    # Use index as x (datetime labels)
    x = df["datetime"].astype(str)

    plt.figure(figsize=(8, 4.5))
    plt.plot(x, df["heart_rate"], marker="o", label="Heart Rate (bpm)")
    plt.plot(x, df["spo2"], marker="s", label="SpO₂ (%)")
    plt.plot(x, df["sleep"], marker="^", label="Sleep (hrs)")
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Date & Time")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(CHART_PATH), exist_ok=True)
    plt.savefig(CHART_PATH)
    plt.close()
    return CHART_PATH


# ---------- Routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    chart = None
    history = None
    cards = None

    if request.method == "POST":
        # Validate inputs
        try:
            hr = float(request.form.get("hr"))
            temp = float(request.form.get("temperature"))
            spo2 = float(request.form.get("spo2"))
            sleep = float(request.form.get("sleep"))
        except Exception:
            result = {
                "prediction": "Error",
                "problems": ["All fields must be numbers."],
                "recommendations": [],
                "status_class": "bad"
            }
            return render_template("index.html", result=result, chart=chart, history=history, cards=cards)

        # ML + rule explainer
        prediction = ml_predict(hr, temp, spo2, sleep)
        problems, recommendations = rule_explain(hr, temp, spo2, sleep)
        status_class = "good" if (prediction == "Healthy" and not problems) else "bad"

        # Persist and analytics
        log_entry(hr, temp, spo2, sleep, prediction)
        df = load_history()
        cards = compute_stats(df)
        chart = generate_chart(df)
        history = df.tail(15).iloc[::-1]  # latest 15, newest first

        result = {
            "prediction": prediction,
            "problems": problems,
            "recommendations": recommendations,
            "status_class": status_class
        }
    else:
        # GET: show current analytics even before first submit
        df = load_history()
        if not df.empty:
            cards = compute_stats(df)
            chart = generate_chart(df)
            history = df.tail(15).iloc[::-1]

    return render_template("index.html", result=result, chart=chart, history=history, cards=cards)


if __name__ == "__main__":
    # host="0.0.0.0" lets you open from your phone on same Wi-Fi
    app.run(debug=True, port=5000)
