import os
import base64
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename

from predict import predict, load_model

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
model = load_model()


@app.route("/", methods=["GET", "POST"])
def index():
    label = None
    prob = None
    image_data = None
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", error="No file part")
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", error="No selected file")
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            label, prob = predict(filepath, model=model)
            # Encode image as base64 for display
            with open(filepath, "rb") as f:
                image_data = base64.b64encode(f.read()).decode()
            os.remove(filepath)
    return render_template("index.html", label=label, prob=prob, image_data=image_data)


if __name__ == "__main__":
    app.run(debug=True)
