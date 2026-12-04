# ناطق – Natiq

تحويل حروف لغة الإشارة العربية (ArSL، الهجاء بالأصابع) لنص ثم لصوت.
MediaPipe Hands → landmarks → MLP للحروف (31 حرف) + RandomForest لإشارات التحكم بالإيدين (مسح / Done / مسافة) → جملة → Piper TTS.

مشروع فريق ناطق – جامعة المنصورة – Huawei ICT Innovation Competition.

## الفولدرات

| الفولدر | فيه إيه |
|---|---|
| `natiq-app/` | النوت بوك النهائي `Natiq_final.ipynb` (تدريب + تقييم + تشغيل)، `live_cell.py` (التشغيل اللايف)، `record_control.py` (تسجيل إشارات التحكم)، `stability.py` |
| `natiq-tts/` | Piper TTS (`piper_speak.py`) ومقارنة أصوات (`compare_tts.py`) |
| `natiq-demo/` | ديمو ويب (كاميرا + MediaPipe في المتصفح) |
| `natiq-architecture/` | رسمة المعمارية (v2 هي المعتمدة) و`cloud-setup-guide.md` |
| `cloud/` | شغل Huawei Cloud (ECS FastAPI + ModelArts + OBS) – ابدأ من هنا |
| `docs/` | ملاحظات قديمة عن هيكل المحاولة التانية (Try2) |

## التشغيل (Windows)

```powershell
py -3.12 -m pip install -r natiq-app\requirements.txt
```
افتح `natiq-app/Natiq_final.ipynb` في VS Code/Jupyter وشغّل الخلايا بالترتيب.

## الملفات اللي مش في الريبو (لازم تجيبها بنفسك)

الملفات دي كبيرة أو بتتولد، فهي في `.gitignore`:

- **الداتاسيت**: Kaggle `ArSL-No-BackGround-V2` (31 حرف). النوت بوك بيستخرج منها `letters.csv`.
- **`sign_model.pkl`** (MLP للحروف) و **`control_model.pkl`** (RandomForest للتحكم): بيتولدوا من `Natiq_final.ipynb`؛ وبيانات التحكم بتتسجل بـ `record_control.py`.
- **صوت Piper**: `ar_JO-SA_miro_V2-high.onnx` و`.onnx.json` من [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) – حطهم جنب النوت بوك (شوف `natiq-tts/piper_speak.py`).

لو حد في الفريق عنده الـ pkl جاهزين، ممكن يتشاركوا على OBS (المخطط في `cloud-setup-guide.md`).

## النتايج المقاسة

- دقة 93.02% على 960 عينة متسجلة (شخص واحد، إضاءة كويسة)؛ ~94% على split عشوائي من Kaggle.
- زمن المعالجة لكل فريم 14–33 ms على CPU لابتوب (بيختلف حسب الجهاز، من غير الكاميرا والشبكة).

## أسرار وكلمات سر

متحطش أي باسورد أو AK/SK في الكود. الكلاود بيقرا من متغيرات البيئة (`HW_IAM_PASSWORD` وغيرها) – شوف `cloud/.env.example`.
