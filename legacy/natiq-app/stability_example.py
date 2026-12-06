"""
How to use stability.py inside the existing Natiq webcam loop.
Lines marked  # NEW  are the only additions. Everything else stands for your
current code (feature extraction, gesture controls, speak()) - keep yours.
Put stability.py next to Project.ipynb.
"""

import time
import cv2
import joblib
import mediapipe as mp

from stability import LandmarkSmoother, StableLetterDetector   # NEW

model = joblib.load("sign_model.pkl")
hands = mp.solutions.hands.Hands(max_num_hands=1,
                                 min_detection_confidence=0.7,
                                 min_tracking_confidence=0.7)   # NEW: 0.7 tracking

smoother = LandmarkSmoother()        # NEW
detector = StableLetterDetector()    # NEW

sentence = ""
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]

        # Your SHAKE detection: run it here on the RAW landmarks,
        # before smoothing, so EMA doesn't soften the shake.
        # if is_shake(hand):
        #     sentence = sentence[:-1]
        #     detector.forget_last()                 # NEW
        #     continue

        smoother.apply(hand)                         # NEW: smooth in place

        features = extract_features(hand)            # YOUR existing function, unchanged
        proba = model.predict_proba([features])[0]   # was model.predict(...)

        letter = detector.update(proba, model.classes_)   # NEW
        if letter is not None:
            sentence += letter

        # show detector.current on screen as the "live" letter if you like

    else:
        smoother.reset()                             # NEW
        detector.hand_lost()                         # NEW
        # Your existing "hand away" timer stays as it is:
        #   away >= 1.5s -> sentence += " "
        #   away >= 3.0s -> speak(sentence); sentence = ""

    cv2.imshow("Natiq", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
