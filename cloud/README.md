# Huawei Cloud – Natiq

المعمارية المعتمدة (2026-12-04):

```
لابتوب (كاميرا + MediaPipe) --landmarks--> ECS (FastAPI) --> ModelArts real-time service --> الحرف
                                   الجملة + Piper TTS بيفضلوا على اللابتوب
OBS: الداتاسيت + ملفات الـ pkl  |  التدريب offline على ModelArts
```

خطوات الإعداد بالتفصيل: [`../natiq-architecture/cloud-setup-guide.md`](../natiq-architecture/cloud-setup-guide.md)

ModelArts built-in Scikit_Learn قديم (0.18.1)، فالخطة صورة Docker مخصوصة على SWR.

**قبل ما تبدأ على الكلاود:** [`PRE_CLOUD_CHECKLIST.md`](PRE_CLOUD_CHECKLIST.md) (اللي يتجرب على جهازك الأول).

## المطلوب يتعمل هنا

- [x] `api/` – سيرفر FastAPI اللي هيشتغل على ECS (متجرب محليًا قدام ModelArts مزيف؛ جزء IAM لسه ما اتجربش على حساب حقيقي)
- [x] `modelarts/model_server/` – Dockerfile + `app.py` (FastAPI على 8080 + `/health`) + `smoke_test.py`
- [ ] سكريبت رفع الداتاسيت والموديلات على OBS
- [x] الـ client يبعت الـ landmarks للـ API مع fallback محلي (`Natiq/notebooks/04_...ipynb`، `NATIQ_PREDICT_URL`)

قاعدة: أي credentials في متغيرات بيئة أو `.env` (متتعملش commit).
