# ناطق: إزاي تبني الجزء بتاع الكلاود على Huawei Cloud

الدليل ده ماشي على الـ architecture الجديدة (`natiq-architecture-v2.png`):

```
لابتوب المستخدم                         Huawei Cloud
[Webcam] -> [Natiq client: MediaPipe] --(1) landmarks--> [ECS: FastAPI web app + API]
                 ^                                              |
                 |                                         (2) predict
            (3) letter                                          v
                 |                                       [ModelArts: real-time service]
[Text + Voice: Piper على اللابتوب] <------------------           |
                                                          (4) load model
                                                                v
                                                   [OBS: dataset + sign_model.pkl + control_model.pkl]
Future work (مش هنبنيها دلوقتي): Database, Redis, Cloud Eye, LTS
```

الفكرة المهمة: الفيديو عمره ما بيطلع من اللابتوب. اللابتوب بيبعت 42 رقم بس (أو 84 لو إيدين)، والكلاود بيرجّع الحرف. تجميع الجملة والـ stability والصوت (Piper) كله بيفضل على اللابتوب زي ما هو في `live_cell.py` النهارده.

---

## 0) قبل ما تبدأ: أهم ملاحظة تقنية

ModelArts فيه engine جاهز اسمه Scikit_Learn، بس النسخة اللي في الدوكيومنتيشن الرسمي **0.18.1 على python2.7/python3.6 ومكتوب جنبها "unavailable soon"**. الموديل بتاعك متدرّب على scikit-learn حديث (Python 3.12/3.13)، والـ pickle مش هيفتح على 0.18.1.
**الحل:** نعمل **custom image** (Docker) فيها نفس نسخة scikit-learn بتاعتك، ونرفعها على SWR، وModelArts يشغّلها كـ real-time service. ده الطريق اللي الدليل ماشي عليه.

عشان تعرف نسختك، في الـ notebook:
```python
import sklearn, sys; print(sklearn.__version__, sys.version)
```
اكتب الرقم ده، هتحطه في الـ Dockerfile بالظبط. (الريبو دلوقتي مثبّت scikit-learn==1.5.2 و numpy==1.26.4؛ شوف `cloud/PRE_CLOUD_CHECKLIST.md`.)

---

## 1) الحساب والـ Region

1. اعمل حساب على Huawei Cloud International (huaweicloud.com/intl). هيطلب وسيلة دفع حتى لو هتستخدم الـ free trial.
2. اختار **Region واحدة** لكل الخدمات (OBS وSWR وModelArts وECS لازم يبقوا في نفس الـ Region، وإلا ModelArts مش هيشوف الـ bucket). اختار Region قريبة من مصر **وفيها ModelArts Inference** (افتح ModelArts console وشوف الـ Regions المتاحة في القايمة فوق).
3. **IAM:** من IAM اعمل user اسمه مثلاً `natiq-api` بصلاحيات ModelArts (و OBS read)، وده اللي ECS هيستخدمه. متحطش باسورد الحساب الأساسي في الكود.
4. في ModelArts console: **Settings / Global Configuration → Add Authorization** (agency) عشان ModelArts يقدر يقرا من OBS وSWR. من غيرها الـ deploy بيفشل.

---

## 2) OBS: تخزين الداتا والموديلات

1. OBS console → **Create Bucket**: الاسم مثلاً `natiq-obs`، نفس الـ Region، Storage class: Standard، **Private** (مش public).
2. اعمل الفولدرات دي وارفع الملفات (من الكونسول أو بأداة **OBS Browser+**):
```
natiq-obs/
  dataset/letters.csv            # landmarks من Kaggle ArSL-No-BackGround-V2
  dataset/my_recordings/         # تسجيلاتك انت (test + control)
  models/v1/sign_model.pkl
  models/v1/control_model.pkl
```
3. كل ما تدرّب نسخة جديدة احفظها في `models/v2/` وهكذا، عشان ترجع لأي نسخة.

---

## 3) ModelArts: التدريب (offline)

عندك طريقتين، الأسهل الأولى:

- **Notebook (DevEnviron):** ModelArts → Development Workspace → Notebook → Create، اختار image فيها Python 3 وCPU spec صغير. ارفع `Natiq_final.ipynb`، نزّل `letters.csv` من OBS، شغّل خلايا التدريب، وارفع الـ pkl الجديدة على `models/vN/`.
  **اقفل الـ notebook (Stop) بعد ما تخلص**، لأنه بيتحسب بالساعة طول ما هو شغال.
- **Training Job:** لو عايز تدريب "رسمي" يتكرر: حوّل خلايا التدريب لسكريبت `train.py` بياخد مسار الـ CSV ويحفظ الـ pkl، واعمل Training Job يقرا من OBS ويكتب على OBS.

للمسابقة، الـ Notebook كفاية وبيتعرض في الفورم كـ "training on ModelArts".

---

## 4) ModelArts: نشر الموديل كـ online inference

### 4.1 كود السيرفر الصغير اللي جوه الـ image

`model_server/app.py`:
```python
import os, joblib, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_DIR = os.environ.get("MODEL_DIR", "/home/ma-user/models")
sign = joblib.load(f"{MODEL_DIR}/sign_model.pkl")
ctrl_path = f"{MODEL_DIR}/control_model.pkl"
ctrl = joblib.load(ctrl_path) if os.path.exists(ctrl_path) else None
app = FastAPI()

class Req(BaseModel):
    type: str = "letter"        # "letter" (42 رقم) أو "control" (84 رقم)
    features: list[float]

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/")
def predict(r: Req):
    m, n = (sign, 42) if r.type == "letter" else (ctrl, 84)
    if m is None or len(r.features) != n:
        return {"error": f"expected {n} features"}
    p = m.predict_proba(np.array(r.features, dtype=float)[None])[0]
    i = int(p.argmax())
    return {"label": str(m.classes_[i]), "confidence": float(p[i])}
```

`model_server/requirements.txt`:
```
fastapi
uvicorn
numpy
joblib
scikit-learn==X.Y.Z   # نفس النسخة اللي طلعت في الخطوة 0 بالظبط
```

`model_server/Dockerfile` (الشروط الرسمية: user اسمه `ma-user` بـ UID 1000 و GID 100، والسيرفر يسمع على `0.0.0.0:8080`، و `/health` للـ health check):
```dockerfile
FROM python:3.12-slim
RUN groupadd -g 100 ma-group 2>/dev/null || true && \
    useradd -m -u 1000 -g 100 ma-user
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY app.py /home/ma-user/app.py
COPY models/ /home/ma-user/models/
USER ma-user
WORKDIR /home/ma-user
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
```
(حط نسخة من `sign_model.pkl` و `control_model.pkl` في `model_server/models/`. الطريقة الأبسط إن الموديل يبقى جوه الـ image؛ ولما تدرّب نسخة جديدة تعمل build جديد بـ tag جديد `v2`. النسخة الأصلية برضه محفوظة في OBS.)

### 4.2 جرّب الـ image على جهازك الأول
```bash
docker build -t natiq-model:v1 model_server
docker run -p 8080:8080 natiq-model:v1
curl -X POST localhost:8080/ -H "Content-Type: application/json" -d "{\"type\":\"letter\",\"features\":[0,0,0,...42 رقم...]}"
```
لو رجع `{"label": "...", "confidence": ...}` يبقى جاهز.

### 4.3 ارفعها على SWR
1. SWR console → Create Organization (مثلاً `natiq`).
2. من SWR خُد **login command** (زرار Generate login command) وشغّله في الترمينال.
3. `docker tag natiq-model:v1 swr.<region>.myhuaweicloud.com/natiq/natiq-model:v1` ثم `docker push ...`.

### 4.4 اعمل Model وبعدين Real-time service
1. ModelArts → **Model Management → Create Model** (في الكونسولات القديمة اسمها AI Application).
   Meta model source: **Container image** → اختار الـ image من SWR. Port: **8080**، Protocol: HTTP، فعّل health check على `/health`. API: `POST /`، request وresponse `application/json`.
2. **Deploy → Real-Time Service**: اختار أصغر **CPU** spec متاحة، instance واحد. الموديل صغير جداً (MLP + RandomForest) ومش محتاج GPU.
3. لما الحالة تبقى **Running**، افتح الـ service وخد الـ **API URL** من تبويب Usage Guides. جرّب من تبويب **Prediction** بنفس الـ JSON.
4. **مهم للفلوس:** الـ real-time service بيتحسب طول ما هو Running. اعمله **Stop** بعد كل تجربة/ديمو، وشغّله قبل العرض.

### 4.5 شكل الـ request والـ response
Request:
```json
{"type": "letter", "features": [0.0, 0.12, ... 42 رقم ...]}
```
Response:
```json
{"label": "Alef", "confidence": 0.93}
```
الـ 42 رقم هما بالظبط ناتج دالة `hand_feats()` في `Natiq/notebooks/natiq_common.py` (كانت `feat()` في `live_cell.py` القديم) (x و y لكل نقطة من الـ 21، بعد طرح نقطة الرسغ والقسمة على أكبر قيمة). للإيدين: ناتج `two_hand_feats()` (84 رقم).

---

## 5) ECS: الـ web app والـ API

### 5.1 إنشاء السيرفر
- ECS → Buy ECS، نفس الـ Region، Pay-per-use.
- Spec: **2 vCPU / 4 GB** كفاية جداً (الشغل التقيل في ModelArts، الـ ECS بس بيوصّل). صورة **Ubuntu 22.04 أو 24.04**.
- **EIP** (public IP) عشان اللابتوب يوصله، bandwidth صغيرة (الطلبات أرقام بس).
- **Security Group:** افتح 22 (SSH) **من الـ IP بتاعك بس**، و 80 و 443 للكل. متفتحش 8000 للعالم.

### 5.2 تسطيب
```bash
ssh root@<EIP>
apt update && apt install -y python3-venv nginx
python3 -m venv /opt/natiq && source /opt/natiq/bin/activate
pip install fastapi uvicorn requests
```

### 5.3 كود الـ API على ECS
`/opt/natiq/api.py`: بياخد الـ landmarks من اللابتوب، بيجيب token من IAM (ويخزنه لأنه صالح حوالي 24 ساعة)، ويبعت لـ ModelArts.
```python
import os, time, requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

REGION   = os.environ["HW_REGION"]          # مثلاً ap-southeast-1
PROJECT  = os.environ["HW_PROJECT_NAME"]    # نفس اسم الـ region غالباً
DOMAIN   = os.environ["HW_ACCOUNT_NAME"]    # اسم الحساب الأساسي
USER     = os.environ["HW_IAM_USER"]        # natiq-api
PASSWORD = os.environ["HW_IAM_PASSWORD"]
INFER_URL = os.environ["MODELARTS_URL"]     # API URL بتاع الـ real-time service
CLIENT_KEY = os.environ["NATIQ_CLIENT_KEY"] # مفتاح بسيط بين اللابتوب والسيرفر

app = FastAPI()
_tok = {"v": None, "t": 0}

def token():
    if _tok["v"] and time.time() - _tok["t"] < 20 * 3600:
        return _tok["v"]
    body = {"auth": {
        "identity": {"methods": ["password"], "password": {"user": {
            "name": USER, "password": PASSWORD, "domain": {"name": DOMAIN}}}},
        "scope": {"project": {"name": PROJECT}}}}      # لازم project scope، مش domain
    r = requests.post(f"https://iam.{REGION}.myhuaweicloud.com/v3/auth/tokens", json=body, timeout=10)
    r.raise_for_status()
    _tok.update(v=r.headers["X-Subject-Token"], t=time.time())
    return _tok["v"]

class Req(BaseModel):
    type: str = "letter"
    features: list[float]

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/predict")
def predict(r: Req, x_natiq_key: str = Header(None)):
    if x_natiq_key != CLIENT_KEY:
        raise HTTPException(401)
    t0 = time.time()
    res = requests.post(INFER_URL, json=r.model_dump(),
                        headers={"X-Auth-Token": token()}, timeout=5)
    out = res.json()
    out["server_ms"] = round((time.time() - t0) * 1000, 1)   # عشان تقيس latency الحقيقي
    return out
```
حط المتغيرات في `/opt/natiq/.env` (مش في الكود ومش على GitHub)، وشغّله كـ systemd service:
```ini
# /etc/systemd/system/natiq.service
[Service]
EnvironmentFile=/opt/natiq/.env
ExecStart=/opt/natiq/bin/uvicorn api:app --host 127.0.0.1 --port 8000
WorkingDirectory=/opt/natiq
Restart=always
[Install]
WantedBy=multi-user.target
```
`systemctl daemon-reload && systemctl enable --now natiq`

بديل أأمن للباسورد: **AK/SK** (Access Key من IAM → My Credentials) وتوقيع الطلب بالـ SDK بتاع Huawei. للمسابقة الـ token كفاية، بس اقفل صلاحيات الـ IAM user على ModelArts بس.

### 5.4 Nginx + HTTPS
- Nginx reverse proxy من 80/443 لـ `127.0.0.1:8000`.
- HTTPS: لو عندك domain، `certbot --nginx` (Let's Encrypt مجاني). لو مفيش domain، الديمو من لابتوب على HTTP بالـ IP شغال، بس اكتب في الفورم إن HTTPS خطوة النشر الجاية. (لو هتعمل نسخة في المتصفح بعدين، الكاميرا في المتصفح محتاجة HTTPS.)

---

## 6) اللابتوب: إزاي الـ client يبعت الـ landmarks

> اتعمل خلاص في `Natiq/notebooks/04_run_natiq_signs_to_text_to_speech.ipynb`: حط `NATIQ_PREDICT_URL` و `NATIQ_CLIENT_KEY` كمتغيرات بيئة. الشرح تحت للمرجع.

في `live_cell.py` غيّر سطر واحد بس. بدل:
```python
p = model.predict_proba(feat(smooth_pts(lm), w, h))[0]
```
استخدم دالة بتسأل الكلاود:
```python
import requests
API = "https://<your-domain-or-EIP>/predict"
KEY = "<NATIQ_CLIENT_KEY>"
sess = requests.Session()

def cloud_predict(f, kind="letter"):
    r = sess.post(API, json={"type": kind, "features": f.ravel().tolist()},
                  headers={"X-Natiq-Key": KEY}, timeout=2)
    return r.json()           # {"label": "...", "confidence": ...}
```
وبعدين `lbl = out["label"] if out["confidence"] >= CONF else 'none'`، وكمّل الـ votes والـ hold زي ما هم.
نصيحتين:
- متبعتش كل فريم (30 FPS = 30 طلب في الثانية). ابعت كل 3 فريمات تقريباً، أو اعمل الطلب في thread عشان الكاميرا ماتقفش.
- خلي `sign_model.pkl` المحلي **fallback**: لو النت قطع أو الطلب أخد أكتر من 2 ثانية، توقّع محلياً. ده كمان ينفعك في الديمو لو النت وحش في القاعة.

**الصوت (Piper):** بيفضل على اللابتوب زي ما هو (ar_JO-SA_miro_V2-high). ده مطابق للـ diagram (Text + Voice على جهة المستخدم)، وبيوفّر bandwidth وتكلفة.

---

## 7) الفلوس والـ free tier (اتأكدت منها 2026-12-04)

- الصفحة الرسمية للـ Free Packages بتقول إن الحسابات الجديدة اللي اتسجلت بعد 1 يناير 2025 ليها free packages لمدة **12 شهر من التسجيل**، كل منتج مرة واحدة لكل يوزر، والعرض ساري لحد **31 ديسمبر 2026**، ومحتاج وسيلة دفع. بعد ما الحصة تخلص بيتحسب بالسعر العادي. **الـ specs والكميات المجانية لكل منتج مش مكتوبة في صفحة الشروط**، لازم تشوفها في صفحة العرض نفسها وانت عامل login: https://activity.huaweicloud.com/intl/en-us/free_packages/
- مش لاقي أرقام رسمية أكيدة لأسعار ECS وModelArts عشان أكتبها هنا. احسبها بنفسك من **Pricing Calculator** في الكونسول لنفس الـ Region والـ spec.
- اللي بيصرف فلوس فعلاً: الـ **ModelArts real-time service** والـ **Notebook** (بالساعة طول ما هم شغالين)، والـ **ECS + EIP**. الـ OBS لملفات بحجمنا (CSV + pkl) صغير جداً.
- **قواعد عشان ماتتفاجئش بفاتورة:** اعمل Budget alert في Billing Center، اعمل Stop للـ service والـ notebook بعد كل تجربة، وامسح الـ EIP لو مش محتاجه.
- اسأل منظمين مسابقة Huawei ICT لو بيدّوا الفرق cloud vouchers (مش متأكد، بس شائع في مسابقات Huawei).

---

## 8) Checklist التجربة

1. [ ] `docker run` محلي و `curl` بيرجع label صح لعينة معروفة (مثلاً عينة Alef من الـ test بتاعك).
2. [ ] الـ real-time service حالتها Running، وتبويب Prediction بيرجع نفس النتيجة.
3. [ ] من ECS: `curl -X POST localhost:8000/predict -H "X-Natiq-Key: ..." -d ...` شغال، ومن غير المفتاح بيرجع 401.
4. [ ] من اللابتوب على الـ EIP/domain شغال، والـ `server_ms` بيظهر.
5. [ ] **نفس الدقة:** شغّل الـ 960 عينة test بتاعتك على الكلاود وقارنها بالـ 93.02% المحلية. لازم تطلع نفس النتيجة بالظبط (نفس الموديل)، لو اختلفت يبقى في مشكلة في الـ features أو نسخة sklearn.
6. [ ] **Latency حقيقي:** سجّل وقت الرحلة كاملة من اللابتوب (من قبل الطلب لحد الرد) على 300 طلب، واحسب mean و p95. **ده الرقم الوحيد اللي ينفع يتكتب في الفورم كـ cloud latency**، وقول في نفس الجملة نوع النت والـ Region.
7. [ ] اقطع النت وتأكد إن الـ fallback المحلي شغال.
8. [ ] Stop للـ service بعد التجربة.

---

## ترتيب الشغل المقترح
1. خطوة 0 (نسخة sklearn) + Dockerfile + تجربة محلية: نص يوم.
2. OBS + SWR + ModelArts deploy: يوم.
3. ECS + API + Nginx: نص يوم.
4. تعديل `live_cell.py` + الـ checklist + قياس الـ latency: نص يوم.

## المصادر
- Model package / custom engine specs: https://support.huaweicloud.com/intl/en-us/inference-modelarts/inference-modelarts-0128.html
- ModelArts supported frameworks (Scikit_Learn 0.18.1): https://support.huaweicloud.com/intl/en-us/modelarts_faq/modelarts_05_0128.html
- Calling a real-time service with a token: https://support.huaweicloud.com/intl/en-us/usermanual-standard-modelarts/inference-modelarts-0023.html
- AK/SK access: https://support.huaweicloud.com/en-us/inference-modelarts/inference-modelarts-0024.html
- Inference code specs: https://support.huaweicloud.com/intl/en-us/inference-modelarts/inference-modelarts-0057.html
- Free packages rules: https://activity.huaweicloud.com/intl/en-us/free_packages/
