import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

last_action_time = 0
cooldown = 2
swipe_threshold = 150
previous_x = {}

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture = ""
    current_time = time.time()
    all_fingers = {}
    all_landmarks = {}
    all_labels = {}

    if results.multi_hand_landmarks and results.multi_handedness:

        # ── PASS 1: collect all hand data ────────────────────────────────
        for idx, (hand_landmarks, handedness) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, c = frame.shape
            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
            all_landmarks[idx] = landmarks

            hand_label = handedness.classification[0].label
            all_labels[idx] = hand_label
            is_right_hand_on_screen = (hand_label == "Left")

            fingers = []
            if is_right_hand_on_screen:
                fingers.append(1 if landmarks[4][0] < landmarks[3][0] else 0)
            else:
                fingers.append(1 if landmarks[4][0] > landmarks[3][0] else 0)

            for tip in [8, 12, 16, 20]:
                fingers.append(1 if landmarks[tip][1] < landmarks[tip - 2][1] else 0)

            all_fingers[idx] = fingers

        # ── PASS 2: check two-hand gestures FIRST (higher priority) ─────
        two_hand_gesture_active = False

        if len(all_fingers) == 2:
            f0 = all_fingers[0]
            f1 = all_fingers[1]

            both_all_open   = (f0 == [1, 1, 1, 1, 1] and f1 == [1, 1, 1, 1, 1])
            both_thumb_only = (f0 == [0, 0, 0, 0, 0] and f1 == [0, 0, 0, 0, 0])

            if both_all_open:
                two_hand_gesture_active = True
                gesture = "BOTH HANDS OPEN -> FAST FORWARD"
                if current_time - last_action_time > cooldown:
                    pyautogui.press('right')
                    last_action_time = current_time

            elif both_thumb_only:
                two_hand_gesture_active = True
                gesture = "BOTH THUMBS -> REWIND"
                if current_time - last_action_time > cooldown:
                    pyautogui.press('left')
                    last_action_time = current_time

        # ── PASS 3: single-hand gestures (skipped if two-hand active) ───
        if not two_hand_gesture_active:
            for idx, fingers in all_fingers.items():
                hand_label = all_labels[idx]

                if fingers == [1, 1, 1, 1, 1]:
                    gesture = "PLAY"
                    if current_time - last_action_time > cooldown:
                        pyautogui.press('space')
                        last_action_time = current_time

                elif fingers == [0, 0, 0, 0, 0]:
                    gesture = "PAUSE"
                    if current_time - last_action_time > cooldown:
                        pyautogui.press('space')
                        last_action_time = current_time

                elif fingers == [0, 1, 1, 0, 0]:
                    gesture = "VOLUME UP"
                    if current_time - last_action_time > cooldown:
                        pyautogui.press('up')
                        last_action_time = current_time

                elif fingers == [0, 1, 0, 0, 1]:
                    gesture = "VOLUME DOWN"
                    if current_time - last_action_time > cooldown:
                        pyautogui.press('down')
                        last_action_time = current_time

                elif fingers == [0, 0, 0, 0, 1]:
                    gesture = "NEXT VIDEO"
                    if current_time - last_action_time > cooldown:
                        pyautogui.hotkey('shift', 'n')
                        last_action_time = current_time

                elif fingers == [0, 1, 0, 0, 0]:
                    gesture = "PREVIOUS VIDEO"
                    if current_time - last_action_time > cooldown:
                        pyautogui.hotkey('shift', 'p')
                        last_action_time = current_time

                # ── Swipe (per hand, only when no two-hand gesture) ──────
                landmarks = all_landmarks[idx]
                current_x = landmarks[0][0]

                if idx not in previous_x:
                    previous_x[idx] = current_x
                else:
                    movement_x = current_x - previous_x[idx]

                    if movement_x > swipe_threshold:
                        gesture = "SLIDE RIGHT -> SKIP"
                        if current_time - last_action_time > cooldown:
                            pyautogui.press('right')
                            last_action_time = current_time
                        previous_x[idx] = current_x

                    elif movement_x < -swipe_threshold:
                        gesture = "SLIDE LEFT -> SKIP BACK"
                        if current_time - last_action_time > cooldown:
                            pyautogui.press('left')
                            last_action_time = current_time
                        previous_x[idx] = current_x

                    else:
                        previous_x[idx] = current_x

                # HUD per hand
                cv2.putText(frame, f"[{hand_label}] {gesture}",
                            (20, 50 + idx * 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, str(fingers),
                            (20, 80 + idx * 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 0), 2)

        # HUD for two-hand gesture
        if two_hand_gesture_active:
            cv2.putText(frame, gesture, (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 200, 255), 2)

    # Clean up hands that left frame
    if results.multi_hand_landmarks:
        active_indices = set(range(len(results.multi_hand_landmarks)))
        previous_x = {k: v for k, v in previous_x.items() if k in active_indices}
    else:
        previous_x.clear()

    cv2.imshow("AirPointer", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()