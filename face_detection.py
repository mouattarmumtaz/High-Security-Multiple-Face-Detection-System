import cv2
import os

# ==========================================
# FILE: face_detection.py
# PURPOSE: Advanced Face, Eyes, Nose, Ears and Lips detection.
# ==========================================

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Load the cascade classifiers
face_cascade = cv2.CascadeClassifier(os.path.join(MODELS_DIR, 'haarcascade_frontalface_default.xml'))
eye_cascade = cv2.CascadeClassifier(os.path.join(MODELS_DIR, 'haarcascade_eye.xml'))
nose_cascade = cv2.CascadeClassifier(os.path.join(MODELS_DIR, 'haarcascade_mcs_nose.xml'))
left_ear_cascade = cv2.CascadeClassifier(os.path.join(MODELS_DIR, 'haarcascade_mcs_leftear.xml'))
right_ear_cascade = cv2.CascadeClassifier(os.path.join(MODELS_DIR, 'haarcascade_mcs_rightear.xml'))
mouth_cascade = cv2.CascadeClassifier(os.path.join(MODELS_DIR, 'haarcascade_mcs_mouth.xml'))

def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Apply Histogram Equalization to drastically improve contrast and help find ALL faces perfectly
    gray = cv2.equalizeHist(gray)
    
    # 1. Detect multiple faces 
    # scaleFactor=1.1 and minNeighbors=8 balances finding many faces while rejecting background noise (like ears).
    # minSize=(50,50) ensures we don't pick up small false positives.
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8, minSize=(50, 50))
    
    for (x, y, w, h) in faces:
        # Draw Face Rectangle and Label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Region of Interest (ROI) for the face area
        # We only look for eyes, nose, ears, lips inside the face to avoid detecting random objects!
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # 2. Detect Eyes within the face ROI
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
            cv2.putText(roi_color, 'eyes', (ex, ey - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
        # 3. Detect Nose within the face ROI
        noses = nose_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))
        for (nx, ny, nw, nh) in noses:
            cv2.rectangle(roi_color, (nx, ny), (nx+nw, ny+nh), (0, 255, 255), 2)
            cv2.putText(roi_color, 'nose', (nx, ny - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            


        # 5. Detect Lips/Mouth within the face ROI
        mouths = mouth_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))
        for (mx, my, mw, mh) in mouths:
            # Lips are typically in the lower half of the face
            if my > h / 2:
                cv2.rectangle(roi_color, (mx, my), (mx+mw, my+mh), (0, 165, 255), 2)
                cv2.putText(roi_color, 'lips', (mx, my - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            
    # 6. Detect Ears globally (not just inside face ROI, as profile faces may not be detected)
    left_ears = left_ear_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(20, 20))
    for (lx, ly, lw, lh) in left_ears:
        cv2.rectangle(frame, (lx, ly), (lx+lw, ly+lh), (255, 0, 255), 2)
        cv2.putText(frame, 'Left Ear', (lx, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
    right_ears = right_ear_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(20, 20))
    for (rx, ry, rw, rh) in right_ears:
        cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (255, 0, 255), 2)
        cv2.putText(frame, 'Right Ear', (rx, ry - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    return frame
