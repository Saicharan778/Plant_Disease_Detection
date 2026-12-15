
from flask import Flask, render_template, request, url_for
import os
from pathlib import Path
from werkzeug.utils import secure_filename
from predict import predict_disease

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return render_template("index.html")

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html")

    filename = secure_filename(file.filename)

    filepath = UPLOAD_FOLDER / filename

    file.save(str(filepath))

    result = predict_disease(filepath)

    image_url = url_for(
        "static",
        filename=f"uploads/{filename}"
    )

    return render_template(
        "index.html",
        image=image_url,
        prediction=result["prediction"],
        description=result["description"],
        treatment=result["treatment"]
    )


if __name__ == "__main__":
    app.run(debug=True)
