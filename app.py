from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():


    # Get form values
    city = request.form.get("city", "")

    precipitation = float(request.form["precipitation"])
    temp_max = float(request.form["temp_max"])
    temp_min = float(request.form["temp_min"])
    wind = float(request.form["wind"])

    # Date processing
    date = pd.to_datetime(request.form["date"])

    year = date.year
    month = date.month
    day = date.day

    # Create input dataframe
    data = pd.DataFrame({
        "precipitation": [precipitation],
        "temp_max": [temp_max],
        "temp_min": [temp_min],
        "wind": [wind],
        "year": [year],
        "month": [month],
        "day": [day]
    })

    # Prediction
    prediction = model.predict(data)[0]

    # Confidence score
    try:
        confidence = round(
            max(model.predict_proba(data)[0]) * 100,
            2
        )
    except:
        confidence = None

    # Weather icons
    icons = {
        "sun": "☀️",
        "rain": "🌧️",
        "drizzle": "🌦️",
        "fog": "🌫️",
        "snow": "❄️"
    }

    # Background images
    backgrounds = {
        "sun": "sun.jpg",
        "rain": "rain.jpg",
        "drizzle": "rain.jpg",
        "fog": "fog.jpg",
        "snow": "snow.jpg"
    }

    icon = icons.get(prediction.lower(), "🌤️")
    bg = backgrounds.get(prediction.lower(), "default.jpg")

    print("Prediction:", prediction)
    print("Background:", bg)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        icon=icon,
        bg=bg,
        city=city,
        precipitation=precipitation,
        temp_max=temp_max,
        temp_min=temp_min,
        wind=wind
    )


if __name__ == "__main__":
    app.run(debug=True)
