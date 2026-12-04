# Huawei Cloud – Natiq

المعمارية المعتمدة (2026-12-04):

```
لابتوب (كاميرا + MediaPipe) --landmarks--> ECS (FastAPI) --> ModelArts real-time service --> الحرف
                                   الجملة + Piper TTS بيفضلوا على اللابتوب
OBS: الداتاسيت + ملفات الـ pkl  |  التدريب offline على ModelArts
```

خطوات الإعداد بالتفصيل: [`../natiq-architecture/cloud-setup-guide.md`](../natiq-architecture/cloud-setup-guide.md)

ModelArts built-in Scikit_Learn قديم (0.18.1)، فالخطة صورة Docker مخصوصة على SWR.

## المطلوب يتعمل هنا

- [ ] `api/` – سيرفر FastAPI اللي هيشتغل على ECS
- [ ] `modelarts/` – Dockerfile + `customize_service.py` للـ inference
- [ ] سكريبت رفع الداتاسيت والموديلات على OBS
- [ ] تعديل `live_cell.py` يبعت الـ landmarks للـ API بدل الموديل المحلي (مع fallback محلي)

قاعدة: أي credentials في متغيرات بيئة أو `.env` (متتعملش commit).
