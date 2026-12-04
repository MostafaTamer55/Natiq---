"""
stability.py  -  Natiq (ناطق)
Makes letter detection stable so the sentence doesn't fill with flicker / wrong letters.

Drop-in: works with the existing MediaPipe Hands + RandomForest (sign_model.pkl) loop.
It does NOT change the features, so the model does NOT need retraining.

What it does (each step has a setting at the top):
  1) EMA smoothing of the 21 hand landmarks (before your feature extraction)
  2) Minimum confidence from model.predict_proba
  3) Majority voting over the last N predictions
  4) Temporal hold: a letter is added only after it stays stable for HOLD_SECONDS,
     and it is not added again until the hand leaves or the letter changes.

Your gesture controls (hand away 1.5s = space, 3s = end sentence -> TTS, shake = delete)
stay in your own code. Just call  detector.hand_lost()  when no hand is seen.
"""

import time
from collections import deque, Counter

# ======================= SETTINGS (tune these) =======================
EMA_ALPHA      = 0.4   # landmark smoothing: 1.0 = no smoothing, smaller = smoother but slower
MIN_CONFIDENCE = 0.6   # ignore predictions whose top probability is below this
VOTE_WINDOW    = 10    # N: how many recent predictions to vote over
VOTE_RATIO     = 0.7   # winner must have >= 70% of the votes in the window
HOLD_SECONDS   = 0.7   # letter must stay stable this long before it is added
# =====================================================================

# Recommended MediaPipe settings (in your notebook):
#   hands = mp.solutions.hands.Hands(max_num_hands=1,
#                                    min_detection_confidence=0.7,
#                                    min_tracking_confidence=0.7)


class LandmarkSmoother:
    """Exponential Moving Average (EMA) over the 21 landmarks.
    new = alpha * current + (1 - alpha) * previous
    """

    def __init__(self, alpha=EMA_ALPHA):
        self.alpha = alpha
        self.prev = None  # list of [x, y, z] from the last frame

    def apply(self, hand_landmarks):
        """Smooths a MediaPipe hand_landmarks object IN PLACE and returns it.
        Your existing feature code can then read hand_landmarks.landmark as usual."""
        pts = hand_landmarks.landmark
        if self.prev is None:
            self.prev = [[p.x, p.y, p.z] for p in pts]
            return hand_landmarks
        a = self.alpha
        for i, p in enumerate(pts):
            px, py, pz = self.prev[i]
            p.x = a * p.x + (1 - a) * px
            p.y = a * p.y + (1 - a) * py
            p.z = a * p.z + (1 - a) * pz
            self.prev[i] = [p.x, p.y, p.z]
        return hand_landmarks

    def reset(self):
        self.prev = None


class StableLetterDetector:
    """Decides WHEN a predicted letter is really meant, and returns it once."""

    def __init__(self, min_confidence=MIN_CONFIDENCE, vote_window=VOTE_WINDOW,
                 vote_ratio=VOTE_RATIO, hold_seconds=HOLD_SECONDS):
        self.min_confidence = min_confidence
        self.vote_ratio = vote_ratio
        self.hold_seconds = hold_seconds
        self.votes = deque(maxlen=vote_window)
        self.current = None        # the stable letter shown on screen
        self.stable_since = None   # time `current` became the stable letter
        self.last_added = None     # last letter added to the sentence (blocks repeats)

    def update(self, proba, classes, now=None):
        """Call once per frame when a hand is visible.
        proba   = model.predict_proba(features)[0]
        classes = model.classes_
        Returns the letter to ADD to the sentence, or None (most frames).
        """
        now = time.time() if now is None else now

        # --- (2) confidence check: low-confidence frames don't vote ---
        best = int(proba.argmax())
        if proba[best] >= self.min_confidence:
            self.votes.append(classes[best])
        # else: keep previous letter, add nothing to the vote window

        if len(self.votes) < self.votes.maxlen:
            return None  # not enough frames yet

        # --- (3) majority voting ---
        letter, count = Counter(self.votes).most_common(1)[0]
        if count / len(self.votes) < self.vote_ratio:
            return None  # hand is moving between letters; wait

        # --- (4) temporal hold ---
        if letter != self.current:
            self.current = letter
            self.stable_since = now
            return None
        if now - self.stable_since < self.hold_seconds:
            return None
        if letter == self.last_added:
            return None  # already added; hand must leave or letter must change
        self.last_added = letter
        return str(letter)

    def hand_lost(self):
        """Call on every frame with NO hand. Clears the votes and allows
        the same letter to be added again (e.g. for double letters)."""
        self.votes.clear()
        self.current = None
        self.stable_since = None
        self.last_added = None

    def forget_last(self):
        """Call after your 'shake = delete' so the deleted letter can be signed again."""
        self.last_added = None
        self.current = None
        self.stable_since = None


# ---------------------------------------------------------------------
# OPTIONAL (needs retraining, NOT used by default):
# Wrist-relative, hand-size-normalized features make the model ignore where
# the hand is in the frame and how far it is from the camera:
#
#   import numpy as np
#   def normalized_features(hand_landmarks):
#       pts = np.array([[p.x, p.y, p.z] for p in hand_landmarks.landmark])
#       pts -= pts[0]                              # wrist becomes (0,0,0)
#       size = np.linalg.norm(pts[9]) or 1.0       # wrist -> middle-finger base
#       return (pts / size).flatten()
#
# If you switch to this, apply the SAME function to letters.csv rows and
# retrain sign_model.pkl; otherwise predictions will be wrong.
# ---------------------------------------------------------------------
