# data/ – الداتا

ملفات الداتا نفسها (csv / صور) **مش بتترفع على GitHub** (في `.gitignore`). الفولدر ده فيه الشرح بس.

```
data/
  own/                       الداتا اللي انت سجلتها بنفسك (منفصلة عن Kaggle)
    control_signs.csv        إشارات التحكم بالإيدين  ← نوت بوك 01
    my_letters_test.csv      حروفك للاختبار بس       ← نوت بوك 02 (SET='test')
    my_letters_train.csv     حروفك للتدريب (اختياري) ← نوت بوك 02 (SET='train')
    my_test_images/<حرف>/    صورك لو عندك (نفس أسماء فولدرات Kaggle)
  kaggle/
    letters.csv              landmarks مستخرجة من صور Kaggle ← نوت بوك 03
```

صور Kaggle الأصلية (`ArSL-No-BackGround-V2`) بتتحط في `dataset/` في جذر الريبو، أو أي مكان وتحدده بمتغير البيئة `NATIQ_DATASET_DIR`.

## الحروف (31 كلاس، إيد واحدة)

`Alef Beh Teh Theh Jeem Hah Khah Dal Thal Reh Zain Seen Sheen Sad Dad Tah Zah Ain Ghain Feh Qaf Kaf Lam Meem Noon Heh Waw Yeh Teh_Marbuta Al Laa`

نفس أسماء فولدرات Kaggle ونفس `model.classes_`. الترجمة للعربي في `AR` جوه `notebooks/natiq_common.py`.

**الشكل:** 42 عمود `x0..x20, y0..y20` + `label` (+ `session`, `person`, `lighting` في ملفاتك).
الـ features من `hand_feats`: الرسغ = (0,0) والقسمة على حجم الإيد، فمكان الإيد وبعدها عن الكاميرا مابيفرقوش.

## إشارات التحكم (4 كلاسات، الإيدين الاتنين)

| label | المعنى |
|---|---|
| `delete` | مسح آخر حرف |
| `Done` | نطق الجملة (تتثبت ثانية بثقة ≥ 0.8) |
| `space` | مسافة |
| `none` | إيدين مش بيعملوا أمر (عشان الموديل يعرف إمتى مايعملش حاجة) |

**الشكل:** 84 عمود `c0..c83` + `label` + `session` + `person`. الـ features من `two_hand_feats`: الإيدين مترتبين بمكان الرسغ (مش يمين/شمال)، ومطروح منهم المتوسط ومقسومين على أكبر قيمة.

## قواعد

- **ملف test عمره ما يدخل التدريب**، وإلا رقم الدقة يبقى مزيف.
- كل التسجيلات append ومعاها `session`، فسجّل على أيام / إضاءات / أشخاص مختلفين من غير ما تمسح القديم.
- اكتب مع أي رقم دقة: عدد العينات، عدد الأشخاص، والإضاءة.

## لو عندك ملفات من النوت بوك القديم

- `my_test_landmarks.csv` ← انقله لـ `data/own/my_letters_test.csv` (نفس الأعمدة، الأعمدة الزيادة اختيارية).
- `letters.csv` ← `data/kaggle/letters.csv`.
- `record_control.py` القديم ماكانش بيحفظ الداتا، فلازم تسجّل إشارات التحكم تاني من نوت بوك 01 لو عايز تعيد تدريب `control_model.pkl`.
