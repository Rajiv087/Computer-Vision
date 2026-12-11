from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HERE = Path(__file__).parent
MODEL = str(HERE / "hand_landmarker.task")

def load_img(name, size=(250,250)): 
    img = cv2.imread(str(HERE/name))
    if img is None: 
        raise SystemExit(f" Could not load {name}")
    return cv2.resize(img, size)


CATS = {
    "index": load_img("catMemes/indexUP.jpg"),
    "thumb": load_img("catMemes/thumbsUP.jpg")
}


def get_gesture(lm): 
    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up   = lm[16].y < lm[14].y
    pinky_up  = lm[20].y < lm[18].y
    others_curled = not (middle_up or ring_up or pinky_up)
    thumb_up = lm[4].y < lm[3].y < lm[2].y

    if index_up and others_curled:
        return "index"
    if thumb_up and not index_up and others_curled:
        return "thumb"
    return None


def overlay(frame, img, x, y): 
    h, w = img.shape[:2]
    frame[y:y+h, x:x+w] = img

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL), 
    num_hands=1,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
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
        gesture = get_gesture(lm)

        if gesture: 
            cat = CATS[gesture]
            fh, fw = frame.shape[:2]
            overlay(frame, cat, fw - cat.shape[1] - 10, 10)

    cv2.imshow("cam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()
