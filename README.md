# Gait Analysis Project

This repository contains a compact, end-to-end Python-based gait analysis application that combines data preparation, model development, and a lightweight web interface for inference and demonstration.

## Repository layout

- `app.py` — Flask-style web server and routes for handling uploads and serving the UI.
- `model_predictor.py` — Inference wrapper that loads serialized models and exposes prediction logic.
- `model_training/` — Preprocessing and training utilities, helper modules and dataset organization. See `model_training/cds.py` for cleaning/feature helpers.
  - `model_training/Dataset/` — labeled subfolders for gait classes (e.g., `concriduction`, `limping`, `noarmswing`, `normal`, `slouch`).
  - `model_training/dataset1.csv` — (example) CSV summary of the dataset.
- `templates/` — HTML templates (e.g., `templates/index.html`).
- `static/` — CSS/JS/image assets used by the frontend.
- `uploads/` — location where user-submitted files are stored (ignored by git).

## What this project does

The system ingests gait data (CSV, frames, or short videos), applies cleaning and feature extraction, trains a classification model to identify gait categories, and serves a web UI to upload new samples and receive predicted gait labels with confidence scores. The codebase is modular: preprocessing and feature extraction are kept separate from modeling and serving so models can be swapped or extended easily.

## Key technologies (typical)

- Python 3.8+
- pandas, numpy — data handling and numeric ops
- scikit-learn — classical ML models, evaluation and serialization
- Optional: TensorFlow/Keras or PyTorch for deep learning models
- OpenCV or MediaPipe — frame extraction and pose/keypoint extraction (if using video)
- Flask — web server and templating

> Note: The exact libraries used in your copy may differ; adjust `requirements.txt` accordingly.

## Quick start (development)

1. Create a virtual environment and install dependencies (create a `requirements.txt` before running if needed):

   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt

2. Run the web app locally:

   python app.py

3. Open your browser at `http://127.0.0.1:5000` (or the address printed by Flask) and use the upload form.

## Dataset (sample links)

Place your datasets under `model_training/Dataset/` and protect sensitive data appropriately. For demo and testing, the following are placeholder Google Drive links to sample datasets — replace them with your real file links or shared-drive links before downloading:

- Sample dataset (small) — https://drive.google.com/file/d/EXAMPLE_FILE_ID_ABC123/view?usp=sharing
- Sample dataset (full)  — https://drive.google.com/file/d/EXAMPLE_FILE_ID_DEF456/view?usp=sharing
- CSV summary example  — https://drive.google.com/file/d/EXAMPLE_FILE_ID_GHI789/view?usp=sharing

To use these with the project, download and unzip (if needed) into `model_training/Dataset/` and ensure folder names match the class labels the model expects.

## Training and inference

- Preprocessing and feature extraction helpers are available under `model_training/` (see `cds.py`).
- Train models locally using your preferred script or a notebook — save the final artifact in `models/` or a `model/` folder (these are in `.gitignore`).
- `model_predictor.py` loads the serialized model and provides a predictable API for `app.py` to call during uploads.

## Deployment notes

- For production, serve the app behind a WSGI server (Gunicorn/Waitress) or containerize with Docker.
- Use Git LFS for large model or dataset versioning, or keep model artifacts in an external storage bucket and fetch at deployment time.

## Contributing and license

Contributions are welcome. Open an issue or a pull request with suggested changes. Add a license file if you plan to open-source the project.

---

If you want, I can also generate a `requirements.txt`, a small Dockerfile, or example training and inference commands tailored to your exact libraries. Replace the sample Google Drive URLs with your real shared links before publishing.
