import cv2
import mediapipe as mp
import math
import numpy as np
import csv
import os

# --- Setup ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# === Make paths relative to this script file ===
# This makes the script runnable from any directory
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Fallback for interactive environments (e.g., Jupyter)
    SCRIPT_DIR = os.getcwd() 

video_folder = os.path.join(SCRIPT_DIR, "Dataset")
csv_filename = os.path.join(SCRIPT_DIR, "dataset1.csv")

videos_processed = 0
videos_skipped = 0

# --- Check 1: Does the 'Dataset' folder exist? ---
if not os.path.exists(video_folder):
    print(f"❌ CRITICAL ERROR: The 'Dataset' folder was not found.")
    print(f"The script is looking for it here: {video_folder}")
    print(f"Please make sure your 'Dataset' folder is in the same directory as this script.")
    exit()

print(f"✅ Found 'Dataset' folder at: {video_folder}")

# --- Check 2: Are there any videos in the folder? ---
try:
    # Using the logic from your first script (only .mp4)
    videos = [f for f in os.listdir(video_folder) if f.endswith(".mp4")]
except FileNotFoundError:
    print(f"❌ CRITICAL ERROR: os.listdir() failed. Check folder permissions for {video_folder}")
    exit()

if not videos:
    print(f"❌ CRITICAL ERROR: No video files (.mp4) were found in {video_folder}.")
    print("Please add your training videos to this folder.")
    exit()

print(f"✅ Found {len(videos)} video file(s) to process.")

# --- Prepare CSV ---
try:
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['NeckRatio', 'RightLegSwing', 'LeftLegSwing', 
                         'LimpRight', 'LimpLeft', 'ArmRight', 'ArmLeft', 'Label'])

        # --- Main Processing Loop ---
        for video_file in videos:
            video_path = os.path.join(video_folder, video_file)
            cap = cv2.VideoCapture(video_path)
            
            # --- Check 3: Can OpenCV open the video? ---
            if not cap.isOpened():
                print(f"  ... ⚠️ SKIPPING: Could not open video file: {video_file}")
                videos_skipped += 1
                continue

            print(f"\n⏳ Processing: {video_file}")

            # Frame counters for this video
            no_total_frame = 0
            no_neck_frame = 0
            no_rightleg_frame = 0
            no_leftleg_frame = 0
            no_limping_right = 0
            no_limping_left = 0
            no_swing_right = 0
            no_swing_left = 0

            while True:
                print('1') # <-- Logic from your first script
                ret, frame = cap.read()
                if not ret:
                    break  # End of video
                
                try:
                    # Process frame with MediaPipe
                    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                except Exception as e:
                    print(f"    ... Warning: MediaPipe failed on one frame: {e}")
                    continue # Skip this frame
                
                lm = results.pose_landmarks
                if not lm:
                    continue

                # --- Landmark conversion (from your first script) ---
                landmarks = []
                h, w, _ = frame.shape
                for p in lm.landmark:
                    landmarks.append((int(p.x * w), int(p.y * h)))

                no_total_frame += 1

                # --- Slouch posture (from your first script) ---
                try:
                    ear = landmarks[8]
                    shoulder = landmarks[12]
                    hip = landmarks[24]
                    ear_angle = math.degrees(math.atan2(hip[1] - shoulder[1], hip[0] - shoulder[0]) -
                                             math.atan2(ear[1] - shoulder[1], ear[0] - shoulder[0]))
                    if abs(ear_angle - 180) > 30:
                        no_neck_frame += 1
                except:
                    pass

                # --- get_angle function (defined inside loop, from your first script) ---
                def get_angle(a, b, c):
                    angle = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]) -
                                         math.atan2(a[1] - b[1], a[0] - b[0]))
                    return abs(angle + 360) if angle < 0 else abs(angle)

                # --- Leg angles (from your first script) ---
                try:
                    r_leg_angle = get_angle(landmarks[24], landmarks[26], landmarks[28])
                    l_leg_angle = get_angle(landmarks[23], landmarks[25], landmarks[27])
                    if 160 < r_leg_angle < 200:
                        no_rightleg_frame += 1
                    if 160 < l_leg_angle < 200:
                        no_leftleg_frame += 1
                except:
                    pass

                # --- Limping (from your first script, using X-coordinates) ---
                try:
                    r_toe, r_heel = landmarks[32][0], landmarks[30][0]
                    l_toe, l_heel = landmarks[31][0], landmarks[29][0]
                    if l_toe > l_heel and l_toe > r_heel:
                        no_limping_left += 1
                    elif l_toe < l_heel and l_toe < r_heel:
                        no_limping_left += 1
                    else:
                        no_limping_right += 1
                except:
                    pass

                # --- Arm swing (from your first script) ---
                try:
                    r_shoulder_angle = get_angle(landmarks[23], landmarks[11], landmarks[15])
                    l_shoulder_angle = get_angle(landmarks[24], landmarks[12], landmarks[16])
                    if abs(r_shoulder_angle) <= 15:
                        no_swing_right += 1
                    if abs(l_shoulder_angle) <= 15:
                        no_swing_left += 1
                except:
                    pass
            
            cap.release()

            # --- Check 4: Did we process any frames? ---
            if no_total_frame == 0:
                print(f"  ... ⚠️ SKIPPING {video_file}: no valid frames were read.")
                videos_skipped += 1
                continue

            # Feature ratios
            neck_ratio = no_neck_frame / no_total_frame
            right_leg_ratio = no_rightleg_frame / no_total_frame
            left_leg_ratio = no_leftleg_frame / no_total_frame
            limp_right = no_limping_right / no_total_frame
            limp_left = no_limping_left / no_total_frame
            arm_right = no_swing_right / no_total_frame
            arm_left = no_swing_left / no_total_frame

            # Label assignment (from your first script)
            label = "Normal"
            if limp_right > 0.75 or limp_left > 0.75:
                label = "Limping"
            elif neck_ratio > 0.6:
                label = "Slouch_Posture"
            elif right_leg_ratio > 0.95 or left_leg_ratio > 0.95:
                label = "Circumduction"
            elif arm_right > 0.90:
                label = "No_Swing_Right"
            elif arm_left > 0.90:
                label = "No_Swing_Left"

            # Write to CSV (using f-string formatting from your first script)
            writer.writerow([f"{neck_ratio:.3f}", f"{right_leg_ratio:.3f}", f"{left_leg_ratio:.3f}",
                             f"{limp_right:.3f}", f"{limp_left:.3f}", f"{arm_right:.3f}", f"{arm_left:.3f}", label])
            
            print(f"  ... ✅ Done. Processed {no_total_frame} frames. Assigned Label: {label}")
            videos_processed += 1

    print(f"\n--- 📊 Processing Complete ---")
    print(f"Successfully created dataset at {csv_filename}")
    print(f"  - Videos processed: {videos_processed}")
    print(f"  - Videos skipped:   {videos_skipped}")
    print("---------------------------------")


except IOError as e:
    print(f"❌ CRITICAL ERROR: Could not write to CSV file: {e}")
    print("Please check file permissions.")
except Exception as e:
    print(f"❌ An unexpected error occurred: {e}")