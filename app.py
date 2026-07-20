from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import tensorflow as tf
import pickle
from PIL import Image
import os

app = Flask(__name__)

# Ensure upload directory exists
UPLOAD_FOLDER = "static/uploads/"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load the trained model and label encoder
model = tf.keras.models.load_model("models/food_spoilage_model.h5")
with open("models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

def preprocess_image(image_path):
    img = Image.open(image_path).resize((128, 128))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if not file:
            return redirect(url_for('index'))

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        # Process the image and predict
        img_array = preprocess_image(file_path)
        prediction = model.predict(img_array)[0]  # Extract probabilities

        # Get prediction probabilities
        fresh_prob = prediction[0] * 100
        spoiled_prob = prediction[1] * 100

        # Determine label
        label_map = {0: "Fresh", 1: "Spoiled"}
        class_index = np.argmax(prediction)
        label = label_map.get(class_index, "Unknown")

        return render_template("result.html",
                               label=label,
                               fresh_prob=fresh_prob,
                               spoiled_prob=spoiled_prob,
                               image=file.filename)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)