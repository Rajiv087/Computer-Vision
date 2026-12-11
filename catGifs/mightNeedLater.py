import cv2 
def createDots(): 
    h, w, _ = frame.shape
    for p in lm: 
        cv2.circle(frame, (int(p.x *w), int (p.y * h)), 4, (0, 255, 0), -1)
            
        index_up = lm[8].y < lm[6].y
        cv2.putText(frame, f"Index up:  {index_up}", (10,40), 
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)