import cv2, numpy as np, mediapipe as mp, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def two_hand_feats(res):
    """84 ميزة لو في إيدين، غير كده None. الترتيب بموضع الرسغ (مش بـ left/right) فمفيش تأثير للقلب."""
    if not res.multi_hand_landmarks or len(res.multi_hand_landmarks) != 2: return None
    hs = sorted(res.multi_hand_landmarks, key=lambda h: h.landmark[0].x)
    pts = np.array([[p.x, p.y] for h in hs for p in h.landmark])   # 42x2
    pts -= pts.mean(0)
    pts /= (np.abs(pts).max() + 1e-6)
    return pts.flatten()

# 'none' = إيدين في أوضاع عادية مش أمر (مفتوحة، بتتحرك، ماسكة بعض، في الطريق للعلامة...)
SIGNS, PER_SIGN = ['delete', 'Done', 'space', 'none'], 300
MIN_DIFF = 0.003     # ما نحفظش الفريم إلا لو الإيدين اتحركوا شوية عن آخر فريم محفوظ (تنوع بدل نسخ متطابقة)

# نفس إعدادات الـ cell الحية (0.5) عشان التسجيل والتشغيل يتطابقوا
hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

data = {}
for lbl in SIGNS:
    feats, rec, last = [], False, None
    while len(feats) < PER_SIGN:
        ok, img = cap.read()
        if not ok: break
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        f = two_hand_feats(res)
        if rec and f is not None and (last is None or np.abs(f - last).mean() > MIN_DIFF):
            feats.append(f); last = f
        cv2.putText(img, f'{lbl}: {len(feats)}/{PER_SIGN} | ' + ('recording - move a little' if rec else 'SPACE to start') + ('' if f is not None else ' | need 2 hands'),
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('record', img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(' '): rec = True
        if k == ord('q'): break
    data[lbl] = np.array(feats)
cap.release(); cv2.destroyAllWindows()

# التقسيم بالترتيب الزمني (آخر 20% من كل علامة للاختبار) عشان الرقم يبقى أقرب للحقيقة،
# لأن العشوائي بيحط فريمات شبه بعض في التدريب والاختبار فبيدّي 100% مزيفة
Xtr, ytr, Xte, yte = [], [], [], []
for lbl, F in data.items():
    cut = int(len(F) * 0.8)
    Xtr += list(F[:cut]); ytr += [lbl] * cut
    Xte += list(F[cut:]); yte += [lbl] * (len(F) - cut)

ctrl = RandomForestClassifier(n_estimators=200, random_state=42).fit(np.array(Xtr), ytr)
print(classification_report(yte, ctrl.predict(np.array(Xte))))

# بعد القياس: أعد التدريب على كل الداتا واحفظ
Xall = np.vstack(list(data.values())); yall = [l for l, F in data.items() for _ in F]
ctrl = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xall, yall)
joblib.dump(ctrl, 'control_model.pkl')
print('saved')
