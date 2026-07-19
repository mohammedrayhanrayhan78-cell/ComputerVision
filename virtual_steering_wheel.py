import cv2
import mediapipe as mp
import pydirectinput
import math

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# make the preview window small and tucked in a corner so it doesn't cover the game
WINDOW_NAME = "Virtual Steering Wheel"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 320, 240)   # small preview
cv2.moveWindow(WINDOW_NAME, 20, 20)       # top-left corner of the screen

# track key states so we don't spam keyDown every frame
key_state = {"w": False, "a": False, "s": False, "d": False}

def set_key(key, should_be_pressed):
    if should_be_pressed and not key_state[key]:
        pydirectinput.keyDown(key)
        key_state[key] = True
    elif not should_be_pressed and key_state[key]:
        pydirectinput.keyUp(key)
        key_state[key] = False

# steering sensitivity — angle (degrees) beyond which A/D triggers
STEER_THRESHOLD = 15

def is_fist(hand_landmarks):
    """Returns True if the hand is closed into a fist (fingertips curled below their middle knuckle)."""
    tips = [mp_hands.HandLandmark.INDEX_FINGER_TIP,
            mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            mp_hands.HandLandmark.RING_FINGER_TIP,
            mp_hands.HandLandmark.PINKY_TIP]
    pips = [mp_hands.HandLandmark.INDEX_FINGER_PIP,
            mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
            mp_hands.HandLandmark.RING_FINGER_PIP,
            mp_hands.HandLandmark.PINKY_PIP]

    curled_count = 0
    for tip, pip in zip(tips, pips):
        tip_y = hand_landmarks.landmark[tip].y
        pip_y = hand_landmarks.landmark[pip].y
        if tip_y > pip_y:  # tip is below its knuckle (image y grows downward) -> finger curled
            curled_count += 1

    return curled_count >= 3  # at least 3 of 4 fingers curled = fist

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
        # collect wrist points for both detected hands, draw them, and check for fists
        wrist_points = []
        any_fist = False
        for hand_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            wrist = hand_lms.landmark[mp_hands.HandLandmark.WRIST]
            wrist_points.append((wrist.x * w, wrist.y * h))
            if is_fist(hand_lms):
                any_fist = True

        # sort by x-coordinate so we don't depend on mediapipe's Left/Right label
        wrist_points.sort(key=lambda p: p[0])
        (lx, ly), (rx, ry) = wrist_points  # left-most and right-most hand on screen

        # angle of the line between the two wrists, relative to horizontal
        dx = rx - lx
        dy = ry - ly
        angle = math.degrees(math.atan2(dy, dx))  # 0 = flat/level wheel

        # draw the "wheel axis" line for visual feedback
        cv2.line(frame, (int(lx), int(ly)), (int(rx), int(ry)), (0, 255, 0), 3)
        cv2.putText(frame, f"Angle: {angle:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if any_fist:
            # either hand closed into a fist -> brake, ignore steering entirely
            set_key("s", True)
            set_key("a", False)
            set_key("d", False)
            set_key("w", False)
            direction_text, color = "BRAKE", (0, 0, 255)
        else:
            set_key("s", False)
            # right hand lower (angle > 0) -> turn RIGHT; left hand lower (angle < 0) -> turn LEFT
            turning_right = angle > STEER_THRESHOLD
            turning_left = angle < -STEER_THRESHOLD

            set_key("d", turning_right)
            set_key("a", turning_left)
            set_key("w", abs(angle) <= STEER_THRESHOLD)  # wheel roughly level -> go straight

            if turning_left:
                direction_text, color = "LEFT", (255, 0, 0)
            elif turning_right:
                direction_text, color = "RIGHT", (0, 0, 255)
            else:
                direction_text, color = "STRAIGHT", (0, 255, 0)

        cv2.putText(frame, direction_text, (int((lx + rx) / 2) - 60, int((ly + ry) / 2) - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    else:
        # need both hands visible to steer; release everything if not
        for k in key_state:
            set_key(k, False)
        cv2.putText(frame, "Show BOTH hands to steer", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Esc to quit
        break

# release all keys before exit
for k in key_state:
    set_key(k, False)
cap.release()
cv2.destroyAllWindows()