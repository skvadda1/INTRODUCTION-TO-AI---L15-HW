import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: UNABLE TO ACCESS CAMERA")
    exit()
print("Hand Tracking has begun. Press q to quit.")
circle_x, circle_y = 300, 300
circle_radius = 40
circle_color = (0,255,0)
prev_x, prev_y = None, None
drawing_canvas = None
def detect_gesture(hand_landmarks):
    landmarks = hand_landmarks.landmark
    tip_ids = [4,8,12,16,20]
    pip_ids = [2,6,10,14,18]
    extended = 0
    if abs(landmarks[tip_ids[0]].x - landmarks[pip_ids[0]].x) > 0.04:
        extended += 1
    for i in range(1,5):
        if landmarks[tip_ids[i]].y < landmarks[pip_ids[i]].y:
            extended += 1
    if extended >= 4:
        return "Open"
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_tip = landmarks[8]
    if thumb_tip.y < thumb_ip.y and index_tip.y > landmarks[6].y:
        return "Thumbs Up"
    elif extended <= 1:
        return "Closed Fist"
    return "Partial"
while True:
    success, frame = cap.read()
    if not success:
        print("FRAME CAPTURE FAILED")
        break
    frame = cv2.flip(frame,1)
    h, w, _ = frame.shape
    if drawing_canvas is None:
        drawing_canvas = frame.copy()*0
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    gesture = "NO HAND DETECTED"
    direction = "NONE"
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)
            gesture = detect_gesture(hand_landmarks)
            wrist = hand_landmarks.landmark[0]
            wrist_x = int(wrist.x*w)
            wrist_y = int(wrist.y*h)
            if prev_x is not None:
                dx = wrist_x - prev_x
                dy = wrist_y - prev_y
                if abs(dx) > abs(dy):
                    if dx > 15:
                        direction = "Right"
                        circle_x += 10
                    elif dx < -15:
                        direction = "Left"
                        circle_x -= 10
                else:
                    if dy > 15:
                        direction = "Down"
                        circle_y += 10
                    elif dy < -15:
                        direction = "Up"
                        circle_y -= 10
            prev_x, prev_y = wrist_x, wrist_y
            thumb = hand_landmarks.landmark[4]
            index = hand_landmarks.landmark[8]
            thumb_pos = (int(thumb.x*w), int(thumb.y*h))
            index_pos = (int(index.x*w), int(index.y*h))
            distance = math.hypot(index_pos[0]-thumb_pos[0], index_pos[1]-thumb_pos[1])
            circle_radius = int(distance/2)
            circle_radius = max(10, min(circle_radius,120))
            if gesture == "Open":
                circle_color = (0,255,0)
            elif gesture == "Closed Fist":
                circle_color = (0,0,255)
            elif gesture == "Thumbs Up":
                circle_color = (255,0,0)
                cv2.line(drawing_canvas,(wrist_x,wrist_y),(circle_x,circle_y),(255,255,0),3)
    else:
        prev_x, prev_y = None, None
        gesture = "NO HAND DETECTED"
    cv2.circle(frame,(circle_x,circle_y),circle_radius,circle_color,-1)
    frame = cv2.add(frame,drawing_canvas)
    status_color = (0,255,0)
    cv2.putText(frame,f"Gesture: {gesture}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,1,status_color,2)
    cv2.putText(frame,f"Direction: {direction}",(10,70),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)
    cv2.imshow("HAND GESTURE DETECTION", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()