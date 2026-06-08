import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Configuration
SCREEN_W, SCREEN_H = pyautogui.size()
CAM_W, CAM_H = 640, 480
SMOOTHING = 5 
pyautogui.FAILSAFE = True

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)
cap.set(3, CAM_W)
cap.set(4, CAM_H)

# State variables
prev_x, prev_y = 0, 0
cloc_x, cloc_y = 0, 0
prev_hand_x = 0

print("System Started. Move eyes to control cursor. Pinch to zoom.")

while True:
    success, frame = cap.read()
    if not success: break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process Landmarks
    face_res = face_mesh.process(rgb_frame)
    hand_res = hands.process(rgb_frame)

    # 1. EYE TRACKING (Cursor)
    if face_res.multi_face_landmarks:
        # Landmark 468 is the center of the left iris
        iris = face_res.multi_face_landmarks[0].landmark[468]
        
        # Map Iris coordinates to Screen (Scaling)
        # We use a tight range [0.4, 0.6] because eye movement is subtle
        target_x = np.interp(iris.x, [0.45, 0.55], [0, SCREEN_W])
        target_y = np.interp(iris.y, [0.45, 0.55], [0, SCREEN_H])
        
        # Smoothing
        cloc_x = prev_x + (target_x - prev_x) / SMOOTHING
        cloc_y = prev_y + (target_y - prev_y) / SMOOTHING
        
        pyautogui.moveTo(cloc_x, cloc_y)
        prev_x, prev_y = cloc_x, cloc_y

    # 2. HAND GESTURES (Slide & Zoom)
    if hand_res.multi_hand_landmarks:
        for hand_lms in hand_res.multi_hand_landmarks:
            index_tip = hand_lms.landmark[8]
            thumb_tip = hand_lms.landmark[4]

            # --- Slide Detection ---
            curr_hand_x = index_tip.x
            if abs(curr_hand_x - prev_hand_x) > 0.1: # Swipe threshold
                if curr_hand_x > prev_hand_x:
                    pyautogui.press('right')
                else:
                    pyautogui.press('left')
                time.sleep(0.3) # Prevent multiple triggers
            prev_hand_x = curr_hand_x

            # --- Zoom Detection (Distance between Thumb and Index) ---
            dist = np.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y)
            if dist < 0.04: # Pinch
                pyautogui.hotkey('ctrl', '-')
            elif dist > 0.15: # Open hand
                pyautogui.hotkey('ctrl', '+')

    # Display (Optional - Disable for better performance)
    cv2.imshow("AI Mouse Controller", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()