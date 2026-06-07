# Bird Species Classifier

This workspace contains a PyTorch model (`bird_species_resnet50.pth`) trained to classify bird species. The following files and directories support running predictions and a simple web app.

## Setup

1. **Create a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Update `predict.py`**
   - Replace the placeholder `dog_classes` list with the actual class names used during training. Order must match the model's output indices.

## Command-line inference

You can test the model on a single image:
```powershell
python predict.py path\to\image.jpg
```

The script will print the predicted class and its probability.

## Web application

A Flask web app lets users upload an image and view the prediction.

1. Start the server:
   ```powershell
   python web_app.py
   ```
2. Open a browser and go to `http://127.0.0.1:5000`.
3. Upload an image and click **Predict**.

## Notes

- The web app stores uploads in `uploads/` and immediately removes them after prediction.
- If you need GPU support, pass `device="cuda"` to `predict.load_model` and ensure PyTorch has CUDA installed.

Feel free to extend the styling, add error handling, or switch frameworks (FastAPI, Streamlit, etc.) for production use.