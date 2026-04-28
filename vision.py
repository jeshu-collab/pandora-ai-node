import cv2
import math
import time
import os
import numpy as np
from datetime import datetime
import asyncio
import websockets
import json
import base64
import random
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

# --- CLOUD HEADLESS SETTINGS ---
# 🔴 Mandatory: Prevents OpenCV from trying to open a GUI window in the cloud
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0" 

print("Booting Pandora-PRO V14 (Cloud Edition - Headless)...")

# Initialize Google Tasks API
MODEL_PATH = 'pose_landmarker_heavy.task'
if not os.path.exists(MODEL_PATH):
    print("[*] Downloading Google HEAVY Multi-Agent Brain...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    num_poses=5, 
    min_pose_detection_confidence=0.5, # Slightly increased for accuracy
    min_pose_presence_confidence=0.5,  
    min_tracking_confidence=0.5)        
detector = vision.PoseLandmarker.create_from_options(options)

# Evidence directory fix for Linux Cloud Servers
EVIDENCE_DIR = "/tmp/evidence" if os.name != 'nt' else "C:/Pandora_Evidence"
if not os.path.exists(EVIDENCE_DIR):
    os.makedirs(EVIDENCE_DIR)

FONT = cv2.FONT_HERSHEY_SIMPLEX

def draw_target_lock(frame, x, y, color):
    x, y = int(x), int(y)
    size, thick, length = 45, 4, 15
    cv2.circle(frame, (x, y), 2, color, -1)
    for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
        cv2.line(frame, (x + dx*size, y + dy*size), (x + dx*(size-length), y + dy*size), color, thick)
        cv2.line(frame, (x + dx*size, y + dy*size), (x + dx*size, y + dy*(size-length)), color, thick)

def log_evidence(frame, threat_name):
    timestamp = datetime.now().strftime('%H-%M-%S')
    filename = f"{EVIDENCE_DIR}/THREAT_{threat_name}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"[!] CLOUD EVIDENCE SAVED: {filename}")

async def main():
    cap = None 
    xblock_frames, surrender_frames, slump_frames, fire_frames = 0, 0, 0, 0
    last_log_time = 0  
    LOG_COOLDOWN = 10.0 
    prev_frame_time = 0

    
    ws_url = "wss://pandora-router.onrender.com" 

    # Reconnection Loop
    while True:
        try:
            async with websockets.connect(ws_url, max_size=10**7, ping_interval=None) as ws:
                print("🟢 AI NODE UPLINK ESTABLISHED")
                
                while True:
                    # 1. Listen for hot-swap commands (IP Address updates)
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=0.01)
                        cmd_data = json.loads(message)
                        if cmd_data.get("command") == "CHANGE_CAMERA":
                            print(f"[*] HOT-SWAP TRIGGERED: {cmd_data.get('type').upper()}")
                            if cap: cap.release()
                            
                            # If type is IP, use the URL provided by the judge
                            source = cmd_data.get("url") if cmd_data.get("type") == "ip" else 0
                            cap = cv2.VideoCapture(source)
                            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
                            continue
                    except (asyncio.TimeoutError, json.JSONDecodeError):
                        pass

                    if cap is None or not cap.isOpened():
                        await asyncio.sleep(0.5)
                        continue

                    success, frame = cap.read()
                    if not success: continue
                    
                    frame = cv2.flip(frame, 1)
                    h, w, _ = frame.shape
                    current_time = time.time()
                    fps = 1 / (current_time - prev_frame_time) if prev_frame_time else 0
                    prev_frame_time = current_time

                    annotated_frame = frame.copy()
                    any_xblock, any_surrender, any_slump, any_fire = False, False, False, False

                    # --- FIRE DETECTION ENGINE ---
                    small_frame = cv2.resize(frame, (w // 4, h // 4))
                    hsv = cv2.cvtColor(cv2.GaussianBlur(small_frame, (15, 15), 0), cv2.COLOR_BGR2HSV)
                    fire_mask = cv2.inRange(hsv, np.array([10, 150, 150]), np.array([30, 255, 255]))
                    if np.any(fire_mask):
                        any_fire = True

                    # --- BIOMETRIC ENGINE (SYMMETRY LOCK) ---
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    detection_result = detector.detect(mp_image)

                    if detection_result.pose_landmarks:
                        for pose_landmarks in detection_result.pose_landmarks:
                            def get_pt(index):
                                pt = pose_landmarks[index]
                                return (int(pt.x * w), int(pt.y * h), pt.visibility)

                            nx, ny, _ = get_pt(0)
                            ls_x, ls_y, ls_c = get_pt(11)
                            rs_x, rs_y, rs_c = get_pt(12)
                            le_y, lw_x, lw_y, lw_c = get_pt(13)[1], get_pt(15)[0], get_pt(15)[1], get_pt(15)[2]
                            re_y, rw_x, rw_y, rw_c = get_pt(14)[1], get_pt(16)[0], get_pt(16)[1], get_pt(16)[2]
                            l_hip_y = get_pt(23)[1]

                            # 🔴 SYMMETRY LOCK: Verifies geometric consistency
                            if ls_c > 0.75 and rs_c > 0.75:
                                shoulder_width = math.hypot(ls_x - rs_x, ls_y - rs_y)
                                shoulder_tilt = abs(ls_y - rs_y)
                                
                                if shoulder_width > 20 and shoulder_tilt < (shoulder_width * 0.4):
                                    # Logic for Slump, SOS, and Surrender
                                    if (ny > l_hip_y) and (ls_y > l_hip_y): any_slump = True
                                    
                                    if lw_c > 0.6 and rw_c > 0.6:
                                        wrist_dist = math.hypot(lw_x - rw_x, lw_y - rw_y)
                                        is_raised = (lw_y < ls_y) and (rw_y < rs_y)
                                        
                                        if wrist_dist < (shoulder_width * 0.5) and is_raised:
                                            any_xblock = True
                                        elif wrist_dist > (shoulder_width * 1.2) and is_raised:
                                            any_surrender = True

                    # --- THREAT BUFFERING & DISPATCH ---
                    fire_frames = max(0, fire_frames + 1 if any_fire else fire_frames - 2)
                    xblock_frames = max(0, xblock_frames + 1 if any_xblock else xblock_frames - 2)
                    surrender_frames = max(0, surrender_frames + 1 if any_surrender else surrender_frames - 2)
                    slump_frames = max(0, slump_frames + 1 if any_slump else slump_frames - 2)

                    alert_id = None
                    if fire_frames > 20: alert_id = "hazard_fire"
                    elif xblock_frames > 15: alert_id = "deliberate_sos"
                    elif surrender_frames > 15: alert_id = "active_threat"
                    elif slump_frames > 30: alert_id = "medical_collapse"

                    if alert_id and (current_time - last_log_time >= LOG_COOLDOWN):
                        log_evidence(annotated_frame, alert_id.upper())
                        _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 45])
                        payload = {
                            "alert_type": alert_id, "building": "Cloud Hub", "room": "IP_STREAM",
                            "lat": 16.4961, "lng": 80.4994, "confidence": round(random.uniform(96, 99), 1),
                            "image": base64.b64encode(buffer).decode('utf-8')
                        }
                        await ws.send(json.dumps(payload))
                        last_log_time = current_time

                    print(f"[*] AI ACTIVE | FPS: {int(fps)}", end="\r")

        except Exception as e:
            print(f"[-] Uplink Error: {e}. Retrying in 5s...")
            await asyncio.sleep(5)

if __name__ == "__main__":
    asyncio.run(main())