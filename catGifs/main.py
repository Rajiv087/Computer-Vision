from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = str(Path(__file__).parent / "hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL), 
    num_hands=1,
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(1``)
while True: 
    ok, frame = cap.read()
    if not ok: 
        break 
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)

    if result.hand_landmarks: 
        lm = result.hand_landmarks[0]

        h, w, _ = frame.shape
        for p in lm: 
            cv2.circle(frame, (int(p.x *w), int (p.y * h)), 4, (0, 255, 0), -1)
        
        index_up = lm[8].y < lm[6].y
        cv2.putText(frame, f"Index up:  {index_up}", (10,40), 
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("cam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()
