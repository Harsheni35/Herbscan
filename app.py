import os
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import tensorflow as tf
import numpy as np
import cv2
import json

app = Flask(__name__)
app.secret_key = "herbscan_secret_key"

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ─────────────────────────────────────────
# LOAD MODEL & DATA
# ─────────────────────────────────────────
model = tf.keras.models.load_model("model.h5")

with open("class_names.json", "r") as f:
    class_indices = json.load(f)

# sort by index
class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]

with open("plant_info.json", "r") as f:
    plant_details = json.load(f)

USERNAME = "admin"
PASSWORD = "1234"

CONFIDENCE_THRESHOLD = 40

# ─────────────────────────────────────────
# PREDICT FUNCTION (FIXED)
# ─────────────────────────────────────────
def predict_leaf(img):

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))

    variants = [
        img_resized / 255.0,
        cv2.flip(img_resized, 1) / 255.0,
        np.clip(img_resized * 1.1, 0, 255).astype(np.uint8) / 255.0,
        np.clip(img_resized * 0.9, 0, 255).astype(np.uint8) / 255.0,
    ]

    batch = np.stack(variants, axis=0)
    predictions = model.predict(batch, verbose=0)
    avg_pred = np.mean(predictions, axis=0)

    # 🔍 DEBUG (very important)
    print("Model output length:", len(avg_pred))
    print("Class names length:", len(class_names))

    class_index = int(np.argmax(avg_pred))
    confidence = float(np.max(avg_pred)) * 100

    # ✅ SAFE TOP 3
    top3_idx = np.argsort(avg_pred)[::-1][:3]
    top3 = []

    for i in top3_idx:
        if i < len(class_names):
            name = class_names[i]
        else:
            name = "Unknown"

        top3.append((name, round(float(avg_pred[i]) * 100, 2)))

    # ✅ SAFE MAIN CLASS
    if class_index < len(class_names):
        plant_name = class_names[class_index]
    else:
        plant_name = "Unknown"

    # LOW CONFIDENCE
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "name": "Not Identified",
            "confidence": round(confidence, 2),
            "top3": top3,
            "details": {
                "scientific_name": "—",
                "benefits": f"Best guess: {top3[0][0]} ({top3[0][1]}%) — confidence too low.",
                "usage": "Please try again with a clear, single-leaf, close-up photo.",
                "disadvantages": "—",
                "health_details": "Tips: Plain background | Single leaf | Good lighting | Close-up",
                "video_link": None
            }
        }

    # GET DETAILS
    details = plant_details.get(plant_name) or next(
        (v for k, v in plant_details.items() if k.lower() == plant_name.lower()),
        {
            "scientific_name": "—",
            "benefits": "Plant identified but details not available yet.",
            "usage": "—",
            "disadvantages": "—",
            "health_details": "—",
            "video_link": None
        }
    )

    return {
        "name": plant_name,
        "confidence": round(confidence, 2),
        "top3": top3,
        "details": details
    }


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == USERNAME and password == PASSWORD:
            session["user"] = username
            return redirect(url_for("scanner"))
        return render_template("login.html", error="Invalid username or password")
    return render_template("login.html")


@app.route("/scanner")
def scanner():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")


@app.route("/predict_upload", methods=["POST"])
def predict_upload():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file received"}), 400

    from werkzeug.utils import secure_filename
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    if img is None:
        return jsonify({"error": "Could not read image"}), 400

    return jsonify(predict_leaf(img))


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
