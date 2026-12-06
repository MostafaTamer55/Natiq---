"""
natiq_common.py  -  الحاجات المشتركة بين كل نوت بوكس ناطق.

أهم قاعدة: نفس دوال الـ features بتتستخدم في التسجيل والتدريب والتشغيل (وفي سيرفر الكلاود).
لو غيّرت hand_feats أو two_hand_feats لازم تعيد تدريب الموديلات.
"""
import os
import json
import platform
from pathlib import Path

import numpy as np

# ---------------- المسارات (كلها نسبة لفولدر الريبو) ----------------
ROOT       = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / 'data'
OWN_DIR    = DATA_DIR / 'own'        # الداتا اللي انت سجلتها بنفسك
KAGGLE_DIR = DATA_DIR / 'kaggle'     # ناتج استخراج داتا Kaggle
MODELS_DIR = ROOT / 'models'

# داتا Kaggle الأصلية (صور): غيّرها لمكانها عندك، أو حط متغير بيئة NATIQ_DATASET_DIR
DATASET_DIR = Path(os.getenv('NATIQ_DATASET_DIR', ROOT / 'dataset' / 'ArSL-No-BackGround-V2'))

LETTERS_CSV        = KAGGLE_DIR / 'letters.csv'          # landmarks من صور Kaggle
CONTROL_SIGNS_CSV  = OWN_DIR / 'control_signs.csv'       # تسجيلات إشارات التحكم (إيدين)
MY_LETTERS_TEST    = OWN_DIR / 'my_letters_test.csv'     # حروفك للاختبار بس (مابتدخلش التدريب)
MY_LETTERS_TRAIN   = OWN_DIR / 'my_letters_train.csv'    # حروفك للتدريب (اختياري)
MY_TEST_IMAGES     = OWN_DIR / 'my_test_images'          # صورك: my_test_images/Alef/*.jpg ...

SIGN_MODEL    = MODELS_DIR / 'sign_model.pkl'      # MLP للحروف (42 feature)
CONTROL_MODEL = MODELS_DIR / 'control_model.pkl'   # RandomForest للتحكم (84 feature)
VERSIONS_JSON = MODELS_DIR / 'versions.json'       # نسخ المكتبات اللي الموديلات اتدربت بيها
PIPER_VOICE   = MODELS_DIR / 'ar_JO-SA_miro_V2-high.onnx'   # وجنبه .onnx.json

FONT_PATH = os.getenv('NATIQ_FONT', r'C:\Windows\Fonts\arial.ttf')

# ---------------- الكاميرا ----------------
CAM_INDEX, CAM_W, CAM_H = 0, 1280, 720

# ---------------- الكلاسات ----------------
AR = {'Alef':'ا','Beh':'ب','Teh':'ت','Theh':'ث','Jeem':'ج','Hah':'ح','Khah':'خ','Dal':'د','Thal':'ذ',
      'Reh':'ر','Zain':'ز','Seen':'س','Sheen':'ش','Sad':'ص','Dad':'ض','Tah':'ط','Zah':'ظ','Ain':'ع',
      'Ghain':'غ','Feh':'ف','Qaf':'ق','Kaf':'ك','Lam':'ل','Meem':'م','Noon':'ن','Heh':'ه','Waw':'و',
      'Yeh':'ي','Teh_Marbuta':'ة','Al':'ال','Laa':'لا'}
LETTERS = list(AR.keys())                              # 31 حرف (نفس أسماء فولدرات Kaggle)
CONTROL_SIGNS = ['delete', 'Done', 'space', 'none']    # none = إيدين مش بيعملوا أمر

FEAT_COLS = [f'x{i}' for i in range(21)] + [f'y{i}' for i in range(21)]   # 42
CTRL_COLS = [f'c{i}' for i in range(84)]                                    # 84


# ---------------- الـ features ----------------
def lm_to_pts(lm):
    """MediaPipe hand landmarks -> مصفوفة 21x2 (x, y بين 0 و 1)."""
    return np.array([[p.x, p.y] for p in lm.landmark])


def hand_feats(pts, w, h):
    """إيد واحدة: 21x2 -> 42 رقم. الرسغ = (0,0) وبنقسم على حجم الإيد."""
    x = pts[:, 0] * w; y = pts[:, 1] * h          # لبكسل عشان النسبة بين x و y تبقى صح
    x, y = x - x[0], y - y[0]
    s = max(np.abs(x).max(), np.abs(y).max()) + 1e-6
    return np.hstack([x / s, y / s])


def two_hand_feats(res):
    """84 رقم لو في إيدين بالظبط، غير كده None. الترتيب بمكان الرسغ (مش left/right)."""
    if not res.multi_hand_landmarks or len(res.multi_hand_landmarks) != 2:
        return None
    hs = sorted(res.multi_hand_landmarks, key=lambda hh: hh.landmark[0].x)
    pts = np.array([[p.x, p.y] for hh in hs for p in hh.landmark])
    pts -= pts.mean(0)
    pts /= (np.abs(pts).max() + 1e-6)
    return pts.flatten()


# ---------------- الكاميرا والعربي على الشاشة ----------------
def open_camera(index=CAM_INDEX, w=CAM_W, h=CAM_H):
    import cv2
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


_font = None
def put_ar(img, txt, pos=(20, 15), color=(255, 0, 0), size=44):
    """OpenCV مابيكتبش عربي، فبنستخدم arabic_reshaper + bidi + PIL."""
    global _font
    import cv2
    from PIL import ImageFont, ImageDraw, Image
    import arabic_reshaper
    from bidi.algorithm import get_display
    if _font is None:
        try:
            _font = ImageFont.truetype(FONT_PATH, size)
        except OSError:
            print('!! الفونت مش موجود:', FONT_PATH, '- العربي ممكن يظهر مربعات')
            _font = ImageFont.load_default()
    txt = get_display(arabic_reshaper.reshape(txt or '...'))
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(pos, txt, font=_font, fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------- نسخ المكتبات (مهم للكلاود) ----------------
def lib_versions():
    import sklearn, joblib
    v = {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
         'numpy': np.__version__, 'joblib': joblib.__version__}
    try:
        import mediapipe
        v['mediapipe'] = mediapipe.__version__
    except Exception:
        pass
    return v


def save_versions(extra=None):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    v = lib_versions()
    if extra:
        v.update(extra)
    VERSIONS_JSON.write_text(json.dumps(v, indent=2, ensure_ascii=False), encoding='utf-8')
    return v


def check_versions():
    """بيحذّر لو scikit-learn دلوقتي غير اللي الموديلات اتدربت بيه."""
    if not VERSIONS_JSON.exists():
        print('!! models/versions.json مش موجود - مش عارفين الموديلات اتدربت بأنهي scikit-learn')
        return
    saved = json.loads(VERSIONS_JSON.read_text(encoding='utf-8'))
    now = lib_versions()
    bad = [k for k in ('scikit-learn', 'numpy') if saved.get(k) != now[k]]
    for k in bad:
        print(f'!! {k} مختلف: الموديل {saved.get(k)} / دلوقتي {now[k]} - '
              'ممكن التحميل يفشل أو النتايج تتغير. نزّل Natiq/requirements.txt أو أعد التدريب.')
    if not bad:
        print('versions OK: scikit-learn', now['scikit-learn'], '| numpy', now['numpy'])


def ensure_dirs():
    for d in (OWN_DIR, KAGGLE_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
