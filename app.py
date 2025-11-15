import os
import logging
import datetime
from flask import Flask, request, render_template, jsonify, url_for
from werkzeug.utils import secure_filename

# --- Import the UPDATED predictor ---
import model_predictor 

# === Setup Flask App ===
app = Flask(__name__)
app.logger.setLevel(logging.INFO)

# --- Configure Folders ---
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

# Folder for temporary user uploads
UPLOAD_FOLDER = os.path.join(SCRIPT_DIR, 'uploads')
# Folder for processed videos (Flask serves this)
STATIC_FOLDER = os.path.join(SCRIPT_DIR, 'static')

# Create folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# === Main Webpage Route ===
@app.route('/')
def home():
    """Renders the main index.html page."""
    return render_template('index.html')

# === Prediction Route (UPDATED) ===
@app.route('/predict', methods=['POST'])
def predict():
    """Handles video upload, analysis, and returns JSON result."""
    
    if 'video' not in request.files:
        app.logger.error("No video file found in request.")
        return jsonify({"error": "No video file found."}), 400

    file = request.files['video']
    if file.filename == '':
        app.logger.error("No video file selected.")
        return jsonify({"error": "No video file selected."}), 400

    if file:
        try:
            # --- 1. Create unique filenames ---
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            original_filename = secure_filename(file.filename)
            
            # Path for the video user uploaded
            input_video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{original_filename}")
            
            # Path to save the processed video
            output_filename = f"{timestamp}_processed.mp4"
            output_video_path = os.path.join(STATIC_FOLDER, output_filename)
            
            # 1. Save the uploaded video
            file.save(input_video_path)
            app.logger.info(f"Video saved to: {input_video_path}")

            # 2. Analyze AND create the new video
            app.logger.info("Starting video analysis and drawing...")
            analysis_results = model_predictor.analyze_and_draw_video(input_video_path, output_video_path)
            
            if "error" in analysis_results:
                app.logger.error(f"Analysis failed: {analysis_results['error']}")
                return jsonify(analysis_results), 500
                
            app.logger.info(f"Analysis complete. Processed video at: {output_video_path}")

            # 3. Delete the ORIGINAL uploaded video
            os.remove(input_video_path)
            app.logger.info(f"Removed temporary file: {input_video_path}")

            # 4. Create the URL for the frontend
            # This generates a URL like '/static/20251027_150000_processed.mp4'
            video_url = url_for('static', filename=output_filename)

            # 5. Return JSON with both analysis and the new video URL
            return jsonify({
                "analysis": analysis_results,
                "video_url": video_url
            })

        except Exception as e:
            app.logger.error(f"An error occurred: {e}")
            # Clean up files if an error occurs
            if 'input_video_path' in locals() and os.path.exists(input_video_path):
                os.remove(input_video_path)
            if 'output_video_path' in locals() and os.path.exists(output_video_path):
                os.remove(output_video_path)
            return jsonify({"error": f"An internal server error occurred: {e}"}), 500

# === Run the App ===
if __name__ == '__main__':
    app.run(debug=True)