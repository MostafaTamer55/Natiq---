# ناطق – Natiq

تحويل حروف لغة الإشارة العربية (ArSL، الهجاء بالأصابع) لنص ثم لصوت.
MediaPipe Hands → landmarks → MLP (128, 64) للحروف (31 حرف) + RandomForest لإشارات التحكم بالإيدين (مسح / Done / مسافة) → جملة → Piper TTS.

مشروع فريق ناطق – جامعة المنصورة – Huawei ICT Innovation Competition.

## الفولدرات

```
Natiq/                     التطبيق كله هنا (اللابتوب)
  requirements.txt         المكتبات بنسخ مثبتة (Windows + Python 3.12)
  requirements-lock-win-py312.txt   كل المكتبات الفرعية بنسخها بالظبط
  notebooks/               بالترتيب (اسم كل نوت بوك = الملف اللي بيطلع منه)
    natiq_common.py        الدوال المشتركة (features، المسارات، الحروف) - نفسها في التدريب والتشغيل
    01_record_control_signs_to_control_signs_csv.ipynb    تسجيل إشارات التحكم  -> data/own/control_signs.csv
    02_live_test_letters_to_my_letters_csv.ipynb          تست الحروف live + تسجيل حروفك + latency -> data/own/my_letters_test.csv
    03_ml_train_to_sign_model_and_control_model_pkl.ipynb التدريب والتقييم + confusion matrix -> models/*.pkl
    04_run_natiq_signs_to_text_to_speech.ipynb            التشغيل: إشارات -> نص -> صوت (Piper)
  data/                    الداتا (مش على GitHub) - own/ تسجيلاتك انت، kaggle/ المستخرج من Kaggle. الشرح في Natiq/data/README.md
  models/                  sign_model.pkl، control_model.pkl، versions.json، صوت Piper (مش على GitHub)
cloud/                     Huawei Cloud: سيرفر ModelArts (Docker) + PRE_CLOUD_CHECKLIST.md
natiq-architecture/        رسمة المعمارية (v2 المعتمدة) و cloud-setup-guide.md
natiq-tts/                 Piper TTS ومقارنة الأصوات
web/                       الموقع: landing page + التطبيق الحي في المتصفح (شوف web/README.md)
natiq-demo/                ديمو ويب قديم (محاكاة)
legacy/natiq-app/          الكود القديم (Natiq_final.ipynb، live_cell.py، record_control.py) للمرجع بس
docs/                      ملاحظات قديمة (Try2)
```

## التشغيل (Windows)

```powershell
cd Natiq
py -3.12 -m pip install -r requirements.txt
```
لازم Python 3.12 (64-bit). كل النسخ مثبتة؛ ماتعملش upgrade لمكتبة لوحدها (السبب مكتوب في أول `requirements.txt`).

افتح فولدر `Natiq/notebooks/` في VS Code/Jupyter:

1. **أول مرة:** حط صور Kaggle في `Natiq/dataset/ArSL-No-BackGround-V2/` (أو حدد مكانها بـ `NATIQ_DATASET_DIR`)، وصوت Piper في `Natiq/models/`.
2. `01` سجّل إشارات التحكم (delete / Done / space / none).
3. `03` درّب الموديلين وقيّمهم.
4. `02` جرّب الحروف live وسجّل حروف للاختبار، وبعدين ارجع لـ `03` تشوف الدقة الحقيقية و الـ confusion matrix.
5. `04` شغّل ناطق.

لو عندك الملفات القديمة: انقل `sign_model.pkl` و `control_model.pkl` لـ `Natiq/models/`، و `letters.csv` لـ `Natiq/data/kaggle/`، و `my_test_landmarks.csv` لـ `Natiq/data/own/my_letters_test.csv`.

## طريقة التحكم

| الحركة | النتيجة |
|---|---|
| إيد واحدة ثابتة على حرف | يتكتب الحرف |
| شيل الإيد 1.5 ثانية | مسافة |
| هز الإيد | مسح آخر حرف |
| `space` / `delete` بالإيدين | مسافة / مسح |
| `Done` بالإيدين ثانية كاملة (ثقة ≥ 0.8) | الجملة تتنطق. مفيش إنهاء تلقائي |

## الملفات اللي مش في الريبو

كبيرة أو بتتولد، فهي في `.gitignore`: الداتاسيت، كل الـ csv، الـ pkl، وصوت Piper (`ar_JO-SA_miro_V2-high.onnx` و `.onnx.json`، شوف `natiq-tts/piper_speak.py`). ممكن تتشارك على OBS (`cloud-setup-guide.md`).

## قبل الكلاود

اقرا [`cloud/PRE_CLOUD_CHECKLIST.md`](cloud/PRE_CLOUD_CHECKLIST.md): نفس scikit-learn 1.5.2 و numpy 1.26.4 على اللابتوب والسيرفر، السيرفر و Docker يتجربوا محليًا بـ `smoke_test.py`، ونفس الدقة محليًا وعلى السيرفر.

## النتايج المقاسة

- على حروف متسجلة مادخلتش التدريب، شخص واحد: **86.2%** (930 عينة) ثم **93.02%** (960 عينة، إضاءة كويسة).
- ~94% على split عشوائي من Kaggle (مش رقم العالم الحقيقي).
- زمن المعالجة لكل فريم 14–33 ms على CPU لابتوب (بيختلف حسب الجهاز، من غير الكاميرا والشبكة).

## أسرار وكلمات سر

متحطش أي باسورد أو AK/SK في الكود. الكلاود بيقرا من متغيرات البيئة (`HW_IAM_PASSWORD` وغيرها) – شوف `cloud/.env.example`.
