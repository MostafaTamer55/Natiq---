import threading, pygame
import cv2, time, numpy as np, joblib, mediapipe as mp
import asyncio, edge_tts, tempfile, os
from collections import deque, Counter
from PIL import ImageFont, ImageDraw, Image
import arabic_reshaper
from bidi.algorithm import get_display

def two_hand_feats(res):
    if not res.multi_hand_landmarks or len(res.multi_hand_landmarks) != 2: return None
    hs = sorted(res.multi_hand_landmarks, key=lambda h: h.landmark[0].x)
    pts = np.array([[p.x, p.y] for h in hs for p in h.landmark])
    pts -= pts.mean(0)
    pts /= (np.abs(pts).max() + 1e-6)
    return pts.flatten()

AR = {'Alef':'ا','Beh':'ب','Teh':'ت','Theh':'ث','Jeem':'ج','Hah':'ح','Khah':'خ','Dal':'د','Thal':'ذ',
 'Reh':'ر','Zain':'ز','Seen':'س','Sheen':'ش','Sad':'ص','Dad':'ض','Tah':'ط','Zah':'ظ','Ain':'ع',
 'Ghain':'غ','Feh':'ف','Qaf':'ق','Kaf':'ك','Lam':'ل','Meem':'م','Noon':'ن','Heh':'ه','Waw':'و',
 'Yeh':'ي','Teh_Marbuta':'ة','Al':'ال','Laa':'لا'}

font = ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf', 44)
def put_ar(img, txt, pos=(20, 15), color=(255, 0, 0)):
    txt = get_display(arabic_reshaper.reshape(txt or '...'))
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(pos, txt, font=font, fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ---------- TTS (مع تجهيز مسبق) ----------
pygame.mixer.init()
cache = {}        # النص -> ملف الصوت الجاهز
pending = set()

# ---- اختار الصوت: Piper (محلي، من غير نت) لو ملف الصوت موجود، وإلا edge_tts ----
# نزّل ملفين من نفس الصوت (.onnx و .onnx.json) وحطهم جنب النوت بوك، مثلا:
# ar_JO-SA_miro_V2-high.onnx  و  ar_JO-SA_miro_V2-high.onnx.json   (انظر natiq-tts/piper_speak.py)
PIPER_VOICE = 'ar_JO-SA_miro_V2-high.onnx'
piper_voice = None
if os.path.exists(PIPER_VOICE):
    try:
        import wave
        from piper import PiperVoice
        piper_voice = PiperVoice.load(PIPER_VOICE, config_path=PIPER_VOICE + '.json')
        print('TTS: Piper', PIPER_VOICE)
    except Exception as e:
        print('Piper فشل، هستخدم edge_tts:', e)
else:
    print('!! ملف صوت Piper مش موجود:', PIPER_VOICE, '- هستخدم edge_tts (محتاج نت)')

def _synth(text, voice='ar-EG-ShakirNeural', rate='-10%'):
    ext = 'wav' if piper_voice else 'mp3'
    path = os.path.join(tempfile.gettempdir(), f'natiq_{abs(hash(text))}.{ext}')
    try:
        if piper_voice:
            with wave.open(path, 'wb') as wf:
                piper_voice.synthesize_wav(text, wf)
        else:
            asyncio.run(edge_tts.Communicate(text, voice, rate=rate).save(path))
        cache[text] = path
    except Exception as e:
        print('TTS error:', e)
    finally:
        pending.discard(text)

def prefetch(text):
    text = text.strip()
    if text and text not in cache and text not in pending:
        pending.add(text)
        threading.Thread(target=_synth, args=(text,), daemon=True).start()

def speak(text):
    text = text.strip()
    def work():
        if text not in cache:
            while text in pending: time.sleep(0.05)
            if text not in cache: _synth(text)
        if text in cache:
            pygame.mixer.music.load(cache[text]); pygame.mixer.music.play()
    threading.Thread(target=work, daemon=True).start()

# ---------- الموديلات ----------
model = joblib.load('sign_model.pkl')
ctrl = joblib.load('control_model.pkl') if os.path.exists('control_model.pkl') else None
if ctrl is None:
    print('!! control_model.pkl مش موجود في', os.getcwd(), '- الإيدين متعطلين')

mp_h = mp.solutions.hands
hands = mp_h.Hands(max_num_hands=2, min_detection_confidence=0.4, min_tracking_confidence=0.5)
draw = mp.solutions.drawing_utils

# ---------- تنعيم النقط (EMA) ----------
ALPHA = 0.4          # أقل = أنعم لكن أبطأ استجابة
smooth = None        # يتصفّر لما الإيد تختفي

def smooth_pts(lm):
    global smooth
    pts = np.array([[p.x, p.y] for p in lm.landmark])
    smooth = pts if smooth is None else (1 - ALPHA) * smooth + ALPHA * pts
    return smooth

def feat(pts, w, h):
    x = pts[:, 0] * w; y = pts[:, 1] * h
    x, y = x - x[0], y - y[0]
    s = max(np.abs(x).max(), np.abs(y).max()) + 1e-6
    return np.hstack([x / s, y / s])[None]

# الحروف: بالثواني (مش بالفريمات) عشان مايتأثرش بالـ FPS
CONF = 0.6
HOLD_S, REPEAT_S = 0.3, 1.0     # تثبيت 0.3 ثانية، وتكرار الحرف كل 1 ثانية لو فضلت ماسكه
CCONF, CHOLD, CREPEAT = 0.5, 3, 12      # للأوامر بالإيدين (فريمات)
DONE_CONF, DONE_HOLD = 0.8, 1.0         # Done: ثقة عالية + ثبات ثانية كاملة (عشان ماتتلخبطش مع space)
GRACE = 0.5                             # تجاهل الإيد الواحدة بعد ما شوفنا إيدين
SPACE_T, END_T = 1.5, 3.0

text, last_sentence, dbg = '', '', ''
votes = deque(maxlen=8); cvotes = deque(maxlen=8); wrist = deque(maxlen=12)
last_lbl, cstable, clast = None, 0, None
done_since, done_fired = None, False
stable_since, last_emit = 0.0, 0.0
last_hand, last_two = time.time(), 0
prev_text, text_changed_at = '', time.time()
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
print('الدقة الفعلية:', cap.get(cv2.CAP_PROP_FRAME_WIDTH), 'x', cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

while True:
    ok, img = cap.read()
    if not ok: break
    h, w, _ = img.shape
    res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    now = time.time()
    n = len(res.multi_hand_landmarks) if res.multi_hand_landmarks else 0

    if n == 2:                                   # أوامر بالإيدين
        last_hand = last_two = now
        votes.clear(); wrist.clear(); last_lbl = None; smooth = None
        for lm in res.multi_hand_landmarks:
            draw.draw_landmarks(img, lm, mp_h.HAND_CONNECTIONS)
        f = two_hand_feats(res)
        if ctrl is not None and f is not None:
            p = ctrl.predict_proba(f[None])[0]
            cmd = ctrl.classes_[p.argmax()]
            dbg = f'{cmd} {p.max():.2f}'
            cvotes.append(cmd if p.max() >= CCONF else 'none')
            top, cnt = Counter(cvotes).most_common(1)[0]
            if top != 'none' and cnt >= 5:
                cstable = cstable + 1 if top == clast else 1
                clast = top
                if top == 'delete' and (cstable == CHOLD or (cstable > CHOLD and (cstable-CHOLD) % CREPEAT == 0)):
                    text = text[:-1]
                if top == 'space' and cstable == CHOLD and text and not text.endswith(' '):
                    text += ' '
        # Done: لازم يتثبت DONE_HOLD ثانية بثقة عالية، ومرة واحدة لكل مسكة
        if ctrl is not None and f is not None and cmd == 'Done' and p.max() >= DONE_CONF:
            done_since = done_since or now
            if now - done_since >= DONE_HOLD and not done_fired and text.strip():
                last_sentence = text.strip(); speak(last_sentence); text = ''; done_fired = True
        else:
            done_since, done_fired = None, False
    elif n == 1 and now - last_two < GRACE:      # إيد ضاعت لحظة: تجاهل
        dbg = ''
        draw.draw_landmarks(img, res.multi_hand_landmarks[0], mp_h.HAND_CONNECTIONS)
        last_hand = now
    elif n == 1:                                 # حروف بإيد واحدة
        dbg = ''
        cvotes.clear(); cstable, clast = 0, None; done_since, done_fired = None, False
        lm = res.multi_hand_landmarks[0]
        last_hand = now
        wrist.append(lm.landmark[0].x)           # الهزة على النقط الأصلية قبل التنعيم
        if len(wrist) == wrist.maxlen and (max(wrist)-min(wrist)) > 0.25:   # هز = مسح
            text = text[:-1]; wrist.clear(); votes.clear(); last_lbl = None; smooth = None
        else:
            p = model.predict_proba(feat(smooth_pts(lm), w, h))[0]
            lbl = model.classes_[p.argmax()] if p.max() >= CONF else 'none'
            votes.append(lbl)
            top, cnt = Counter(votes).most_common(1)[0]
            if top != 'none' and cnt >= 7:
                if top != last_lbl:              # حرف جديد: ابدأ عدّ الثبات
                    last_lbl, stable_since, last_emit = top, now, 0.0
                if now - stable_since >= HOLD_S and (last_emit == 0.0 or now - last_emit >= REPEAT_S):
                    text += AR.get(top, ''); last_emit = now
            else:
                last_lbl = None
        draw.draw_landmarks(img, lm, mp_h.HAND_CONNECTIONS)
    else:                                        # مفيش إيد
        dbg = ''
        votes.clear(); cvotes.clear(); wrist.clear(); smooth = None
        last_lbl, cstable, clast = None, 0, None
        gap = now - last_hand
        if SPACE_T < gap < END_T and text and not text.endswith(' '):
            text += ' '
        # الإنهاء بعلامة Done بس (مفيش إنهاء تلقائي)

    # جهّز الصوت لما الجملة تثبت ثانية
    if text != prev_text:
        prev_text, text_changed_at = text, now
    elif text.strip() and now - text_changed_at > 1.0:
        prefetch(text)

    img = cv2.flip(img, 1)   # مرايا للعرض فقط
    img = put_ar(img, text[-30:] or last_sentence[-30:])
    cv2.putText(img, dbg, (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Natiq', img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break
cap.release(); cv2.destroyAllWindows()
