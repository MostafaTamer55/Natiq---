# قبل ما تدخل على Huawei Cloud: اللي يتعمل ويتجرب على جهازك الأول

الفكرة: أي حاجة تقدر تكسرها محليًا ببلاش، اكسرها محليًا. الكلاود بيتحسب بالساعة، والأخطاء هناك أصعب في التتبع.

المعمارية: لابتوب (كاميرا + MediaPipe) ← ECS (FastAPI) ← ModelArts real-time service (custom image على SWR) ← الحرف. الجملة و Piper بيفضلوا على اللابتوب.

## 1. النسخ (أهم حاجة)

- [ ] نفس **scikit-learn 1.5.2 و numpy 1.26.4 و scipy 1.17.1 و joblib 1.6.0** في 3 أماكن: `Natiq/requirements.txt` (اللابتوب)، `cloud/modelarts/model_server/requirements.txt` (السيرفر)، والنسخ اللي الـ pkl اتدرب بيها. كلهم مثبتين في الريبو.
  - scikit-learn 1.5.2 لأن `MLPClassifier(early_stopping=True)` مع أسماء الحروف بيقع على 1.6.x و 1.7.x (اتجرب).
  - numpy 1.26.4 لأن mediapipe 0.10.21 محتاج numpy أقل من 2، وملف pkl اتعمل بـ numpy 2 مابيتفتحش على numpy 1.
  - mediapipe 0.10.14 القديم مبقاش موجود على PyPI، فالـ pin القديم كان بيفشل في التسطيب. الجديد 0.10.21 (لسه فيه `mp.solutions.hands`).
- [ ] نزّل المكتبات على اللابتوب من `Natiq/requirements.txt` في venv جديد، وأعد تدريب الموديلين من نوت بوك `03`. تأكد إن `Natiq/models/versions.json` فيه `"scikit-learn": "1.5.2"` و `"numpy": "1.26.4"`. الـ pkl القديمين مش معروف اتدربوا بأنهي نسخ.
- [ ] نفس **Python** (3.12) في اللابتوب و `FROM python:3.12-slim` في الـ Dockerfile.
- [ ] لو حصل اختلاف على جهازك، نزّل من `Natiq/requirements-lock-win-py312.txt` (كل المكتبات الفرعية بنسخها).

## 2. السيرفر محليًا من غير Docker (5 دقايق)

```powershell
cd cloud\modelarts\model_server
py -3.12 -m pip install -r requirements.txt
$env:MODEL_DIR = "..\..\..\Natiq\models"
py -3.12 -m uvicorn app:app --port 8080
# في ترمينال تاني:
py -3.12 smoke_test.py
```
- [ ] `smoke_test.py` كله PASS (health + حرف + تحكم + رفض عدد غلط).
- [ ] شغّل نوت بوك `04` مع `$env:NATIQ_PREDICT_URL = "http://127.0.0.1:8080/"` وتأكد إن السطر تحت بيكتب `[api]`، وبعدين اقفل السيرفر وتأكد إنه بقى `[local]` من غير ما البرنامج يقع (fallback).

## 3. الـ Docker image محليًا

```powershell
mkdir cloud\modelarts\model_server\models
copy Natiq\models\sign_model.pkl, Natiq\models\control_model.pkl cloud\modelarts\model_server\models\
docker build --platform linux/amd64 -t natiq-model:v1 cloud\modelarts\model_server
docker run --rm -p 8080:8080 natiq-model:v1
py -3.12 cloud\modelarts\model_server\smoke_test.py
```
- [ ] الـ image بتبني وبتشتغل، والـ smoke test PASS (فولدر `models/` جوه `model_server` في `.gitignore`).
- [ ] `--platform linux/amd64` لأن ModelArts CPU بيشغّل x86.
- [ ] الـ image بتشتغل بـ UID 1000 / GID 100 (موجود في الـ Dockerfile، ModelArts بيطلبه).
- [ ] حجم الـ image معقول (`docker images`)؛ الموديلين صغيرين.

## 4. نفس النتيجة بالظبط

- [ ] شغّل ملف الاختبار بتاعك (`Natiq/data/own/my_letters_test.csv`) على السيرفر المحلي وقارن بالدقة المحلية من نوت بوك `03`. لازم يطلعوا **نفس الرقم بالظبط**. لو اختلفوا يبقى في فرق في الـ features أو النسخ.

## 5. الحاجات اللي لسه ناقصة في الريبو (لازم تتعمل قبل ECS)

- [ ] `cloud/api/` – سيرفر FastAPI بتاع ECS (`/predict` بمفتاح `X-Natiq-Key`، بيبعت لـ ModelArts). الكود موجود كمثال في `natiq-architecture/cloud-setup-guide.md` قسم 5.3 بس مش متحط كملفات ولا متجرب.
- [ ] سكريبت رفع `Natiq/models/` و `Natiq/data/` على OBS (أو ارفعهم يدوي من الكونسول أول مرة).
- [ ] `.env` محلي من `cloud/.env.example` (مفتاح العميل، عنوان ModelArts، AK/SK) – **مايترفعش على GitHub**.

## 6. بعد كده على الكلاود

كمّل من `natiq-architecture/cloud-setup-guide.md` (SWR ← ModelArts ← ECS)، والـ checklist في قسم 8 هناك. افتكر تعمل **Stop** للـ real-time service بعد كل تجربة.
