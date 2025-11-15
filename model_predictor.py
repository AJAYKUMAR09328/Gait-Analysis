import cv2
import mediapipe as mp
import math
import numpy as np
import joblib
import os
import logging
# === Setup ===
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

MODEL_PATH = os.path.join(SCRIPT_DIR, "gait_model.pkl")
ENCODER_PATH = os.path.join(SCRIPT_DIR, "label_encoder.pkl")

# === Load Models ===
try:
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose()
    logger.info("✅ Model, encoder, and MediaPipe loaded successfully.")
except Exception as e:
    logger.error(f"❌ CRITICAL: Error loading models: {e}")
    model = None
    label_encoder = None

# === Landmark Indices ===
rl1, rl2, rl3 = 24, 26, 28
ll1, ll2, ll3 = 23, 25, 27
left_ear, left_shoulder, left_hip = 8, 12, 24
rs1, rs2, rs3 = 23, 11, 15
ls1, ls2, ls3 = 24, 12, 16

# === Utility Functions ===
def get_angle(p1, p2, p3):
    angle = math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0]) -
                         math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
    if angle < 0:
        angle += 360
    return angle

def get_neck_angle(ear, shoulder, hip):
    angle = math.degrees(math.atan2(hip[1] - shoulder[1], hip[0] - shoulder[0]) -
                         math.atan2(ear[1] - shoulder[1], ear[0] - shoulder[0]))
    if angle < 0:
        angle += 360
    return angle

# === MAIN ANALYSIS FUNCTION (UPDATED) ===
def analyze_and_draw_video(video_path, output_video_path):
    """
    Analyzes a video AND saves a new video with drawings.
    Returns the analysis results.
    """
    if model is None or label_encoder is None:
        logger.error("analyze_video called, but models are not loaded.")
        return {"error": "Models are not loaded. Check server logs."}

    # --- Counters ---
    no_total_frame = 0
    no_neck_frame = 0
    no_rightleg_frame = 0
    no_leftleg_frame = 0
    no_limping_right = 0
    no_limping_left = 0
    no_swing_right = 0
    no_swing_left = 0
    check_lead_foot = 0

    # --- Load Video ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video file: {video_path}")
        return {"error": f"Could not open video file: {video_path}"}

    # --- Get Video Properties for Saving ---
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # --- Create Video Writer ---
    # We use 'mp4v' codec for .mp4 files
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))
    
    if not video_writer.isOpened():
        logger.error(f"Could not create video writer for: {output_video_path}")
        return {"error": f"Could not create video writer."}

    logger.info(f"Processing video: {video_path}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # --- Process the frame ---
        try:
            img = frame # Use 'img' to match biomechanics script
            results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            # Draw skeleton
            mp_draw.draw_landmarks(img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
        except Exception as e:
            logger.warning(f"MediaPipe processing failed on a frame: {e}")
            video_writer.write(frame) # Write original frame if processing fails
            continue

        lmList = []
        if results.pose_landmarks:
            for id, lm in enumerate(results.pose_landmarks.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append((cx, cy))

        # --- Run Analysis & Drawing Logic (from biomechanicsofgate.py) ---
        if len(lmList) == 33:
            no_total_frame += 1
            
            try:
                # --- Leg Angles ---
                right_angle = get_angle(lmList[rl1], lmList[rl2], lmList[rl3])
                left_angle = get_angle(lmList[ll1], lmList[ll2], lmList[ll3])
                cv2.putText(img, str(int(right_angle)), (lmList[rl2][0] - 50, lmList[rl2][1] + 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(img, str(int(left_angle)), (lmList[ll2][0] - 50, lmList[ll2][1] + 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

                # --- Arm Swing Angles ---
                right_shoulder_angle = get_angle(lmList[rs1], lmList[rs2], lmList[rs3])
                left_shoulder_angle = get_angle(lmList[ls1], lmList[ls2], lmList[ls3])
                cv2.putText(img, str(int(right_shoulder_angle)), (lmList[rs2][0] - 50, lmList[rs2][1] + 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                cv2.putText(img, str(int(left_shoulder_angle)), (lmList[ls2][0] - 50, lmList[ls2][1] + 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

                # --- Circumduction ---
                if 200 > right_angle > 160: no_rightleg_frame += 1
                if 200 > left_angle > 160: no_leftleg_frame += 1
                
                # --- Slouch posture ---
                left_ear_angle = get_neck_angle(lmList[left_ear], lmList[left_shoulder], lmList[left_hip])
                cv2.putText(img, str(int(left_ear_angle) - 180), (lmList[left_shoulder][0] - 50, lmList[left_shoulder][1] + 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
                if left_ear_angle - 180 > 30 or left_ear_angle - 180 < -30:
                    no_neck_frame += 1

                # --- Gait limping ---
                right_heel_index_x = lmList[30][0]
                left_toe_index_x = lmList[31][0]
                left_heel_index_x = lmList[29][0]
                if left_toe_index_x > left_heel_index_x:
                    if left_toe_index_x > right_heel_index_x:
                        check_lead_foot = 1; no_limping_left += 1
                    else:
                        check_lead_foot = 0; no_limping_right += 1
                elif left_toe_index_x < left_heel_index_x:
                    if left_toe_index_x < right_heel_index_x:
                        check_lead_foot = 1; no_limping_left += 1
                    else:
                        check_lead_foot = 0; no_limping_right += 1

                # --- No arm swing ---
                if left_shoulder_angle <= 15 and left_shoulder_angle >= -15: no_swing_left += 1
                if right_shoulder_angle <= 15 and right_shoulder_angle >= -15: no_swing_right += 1

                # --- Draw Text Overlays ---
                if check_lead_foot:
                    cv2.putText(img, "Lead foot : left", (50, 350), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 2)
                else:
                    cv2.putText(img, "Lead foot : right", (50, 350), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 2)

                # --- Draw Final Risk Text (based on ratio *so far*) ---
                if no_total_frame > 0:
                    if (no_limping_right / no_total_frame > 0.75 or no_limping_left / no_total_frame > 0.75):
                        cv2.putText(img, "Gait abnormal - risk : Limping", (50, 150), cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 2)
                    if no_neck_frame / no_total_frame > 0.6:
                        cv2.putText(img, "Gait abnormal - risk : Slouch posture", (50, 125), cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 2)
                    # Add other risk text here if needed...

            except Exception as e:
                logger.warning(f"Error during landmark drawing: {e}")
                pass # Continue if one frame fails drawing
        
        # --- Save the annotated frame ---
        video_writer.write(img)

    # --- Release everything ---
    cap.release()
    video_writer.release()
    logger.info(f"Video processing finished. Output saved to: {output_video_path}")

    # --- Compute Final Feature Ratios ---
    if no_total_frame == 0:
        logger.error("No valid frames found in video.")
        return {"error": "No valid frames found in video."}

    features = np.array([[
        no_neck_frame / no_total_frame,
        no_rightleg_frame / no_total_frame,
        no_leftleg_frame / no_total_frame,
        no_limping_right / no_total_frame,
        no_limping_left / no_total_frame,
        no_swing_right / no_total_frame,
        no_swing_left / no_total_frame
    ]])

    # --- Get Model Prediction ---
    try:
        predicted_class = model.predict(features)[0]
        predicted_label = label_encoder.inverse_transform([predicted_class])[0]
        probabilities = model.predict_proba(features)[0]
        all_labels = label_encoder.classes_
    except Exception as e:
        logger.error(f"Model prediction failed: {e}")
        return {"error": f"Model prediction failed: {e}"}

    # --- Format and Return Results ---
    return {
        "predictedLabel": predicted_label,
        "labels": all_labels.tolist(),
        "probabilities": probabilities.tolist()
    }

# --- Test block (no changes needed) ---
if __name__ == "__main__":
    test_video_filename = "5.mp4" 
    test_video_path = os.path.join(SCRIPT_DIR, "model_training", "Dataset", test_video_filename) 
    
    # --- Define an output path for testing ---
    test_output_path = os.path.join(SCRIPT_DIR, "test_output.mp4")
    
    if not os.path.exists(test_video_path):
        logger.warning(f"Test video not found at {test_video_path}. Skipping test run.")
    else:
        logger.info(f"Testing with video: {test_video_path}")
        
        # --- Test the new function ---
        results = analyze_and_draw_video(test_video_path, test_output_path)
        
        print("--- Analysis Results ---")
        import json
        print(json.dumps(results, indent=2))
        print(f"\n--- Test video saved to: {test_output_path} ---")