# Natiq – Arabic TTS alternatives (self-hosted)

Researched 2026-12-03. Goal: replace `oddadmix/tiny-voca-arabic` (poor quality) and `edge_tts` (online, unofficial) with a model we can run on our own server (Huawei Cloud ECS / ModelArts).

## Test sentences (`sentences.txt`)
- s1: صباح الخير، إزيك النهارده؟
- s2: عايز أشرب مية لو سمحت
- s3: أنا اسمي أحمد، وده مشروع ناطق

## Candidates

| Model | Dialect | License | Size | Needs GPU? | Tested here? |
|---|---|---|---|---|---|
| **Piper ar_JO voices** (kareem, SA_dii, SA_miro_V2) | MSA-ish (Jordanian speakers) | MIT | ~63 MB ONNX each | No, CPU is plenty | **Yes** – `samples/piper-*` |
| **oddadmix/chatterbox-egyptian-v0** | Egyptian | MIT (base Chatterbox is MIT) | 0.5B params | GPU recommended, CPU slow | No (blocked, see below) |
| **NAMAA-Space/NAMAA-Egyptian-TTS** | Egyptian | MIT (Chatterbox fine-tune) | 0.5B | GPU recommended | No |
| **mohammedaly22/VoiceTut-TTS** | Egyptian + English code-switch | Apache-2.0 (card) | 0.6B | Yes. Card: RTF ~1.13 on a T4 GPU (slower than real time) | No |
| KickItLikeShika/NileTTS-XTTS | Egyptian | Card says Apache-2.0, but it is a fine-tune of XTTS-v2 whose license (Coqui CPML) is non-commercial → legal risk | ~1.8 GB | GPU recommended; needs a 6 s reference voice | No |
| abdullah-khaled/xtts-egyptian-arabic | Egyptian | CPML, non-commercial, "not for production" | ~1.8 GB | GPU | Excluded |
| MAdel121/f5-tts-egyptian-arabic | Egyptian (drifts to MSA) | CC-BY-NC-4.0, unfinished checkpoint | 5.4 GB | GPU | Excluded |

## Measured speed (Piper only)
Measured in the cloud test container: Intel Xeon @ 2.30 GHz, 4 vCPU, no GPU, `piper-tts` 1.x, after one warm-up call.

| Voice | Generation time per sentence | Audio length | RTF |
|---|---|---|---|
| ar_JO-SA_miro_V2-high | 0.08–0.11 s | 1.9–2.8 s | ~0.04 |
| ar_JO-SA_dii-high | 0.09–0.16 s | 2.2–2.9 s | 0.04–0.07 |
| ar_JO-kareem-medium | 0.12–0.13 s | 2.7–3.7 s | 0.04–0.05 |
| ar_JO-kareem-low | 0.09–0.10 s | 2.7–3.7 s | ~0.03 |

Model load: ~0.5 s. RTF 0.04 = about 25x faster than real time on CPU. No numbers were measured for the Egyptian models.

## Self-test on your machine
Run `compare_tts.py` (setup steps at the top of the file) to generate the same sentences with chatterbox-egyptian, NAMAA-Egyptian, tiny-voca and Piper and print timings.

## Not done yet
- Egyptian models and tiny-voca-arabic were **not** synthesized: huggingface.co is blocked by this cloud environment's network policy, so their weights could not be downloaded.

## Recommendation
1. **Now / deployment-safe:** Piper (`piper_speak.py`). MIT, tiny, real-time on a cheap CPU ECS, no internet at runtime. Weakness: MSA-sounding, not Egyptian.
2. **If Egyptian sound matters:** `oddadmix/chatterbox-egyptian-v0` or `NAMAA-Egyptian-TTS` (both MIT). Need a GPU (ModelArts / GPU ECS) for acceptable latency. Must be listened to first.
3. Avoid XTTS-based and F5 Egyptian models for the competition/product because of non-commercial licenses.
