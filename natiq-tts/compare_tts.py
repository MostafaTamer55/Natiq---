# Natiq - compare Arabic TTS models on your own machine (Windows / Linux, CPU or NVIDIA GPU)
#
# Generates the same 3 sentences with:
#   1) oddadmix/chatterbox-egyptian-v0   (Egyptian, MIT)
#   2) NAMAA-Space/NAMAA-Egyptian-TTS    (Egyptian, MIT)
#   3) oddadmix/tiny-voca-arabic         (MSA, Apache-2.0)  - the current one, for reference
#   4) Piper ar_JO-kareem-medium         (MSA, MIT)         - optional, CPU-fast
# Saves wav files to ./tts_out/<model>_s<N>.wav and prints the time of every generation.
# Each model runs inside try/except, so if one fails the others still run.
#
# Setup (in Anaconda Prompt) - use a NEW env with Python 3.11, chatterbox does not work on 3.13:
#   conda create -n natiq-tts python=3.11 -y
#   conda activate natiq-tts
#   (NVIDIA GPU only) pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
#   pip install chatterbox-tts onnxruntime soundfile huggingface_hub safetensors piper-tts ipykernel
#   python -m ipykernel install --user --name natiq-tts      # then pick "natiq-tts" kernel in VS Code
# Run:
#   python compare_tts.py            (or paste into one notebook cell)
# First run downloads ~4-5 GB of models. On CPU the two Chatterbox models are slow (expect many seconds per sentence).

import os, sys, time, gc, wave

SENTENCES = [
    "صباح الخير، إزيك النهارده؟",
    "عايز أشرب مية لو سمحت",
    "أنا اسمي أحمد، وده مشروع ناطق",
]
OUT = os.path.abspath("tts_out")
os.makedirs(OUT, exist_ok=True)
RESULTS = []

import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None
    DEVICE = "cpu"
print("Device:", DEVICE, "| outputs ->", OUT)


def sync():
    if torch is not None and DEVICE == "cuda":
        torch.cuda.synchronize()


def record(model, i, secs, audio_len):
    rtf = secs / audio_len if audio_len else float("nan")
    RESULTS.append((model, i, secs, audio_len, rtf))
    print(f"  {model:22s} s{i}: {secs:6.2f}s to generate | audio {audio_len:5.2f}s | RTF {rtf:.2f}")


def free():
    gc.collect()
    if torch is not None and DEVICE == "cuda":
        torch.cuda.empty_cache()


def run_chatterbox(name, model, **gen_kwargs):
    model.generate(text="تجربة", language_id="ar", **gen_kwargs)  # warm-up, not timed
    for i, s in enumerate(SENTENCES, 1):
        sync(); t = time.perf_counter()
        wav = model.generate(text=s, language_id="ar", **gen_kwargs)
        sync(); secs = time.perf_counter() - t
        audio = wav.squeeze(0).detach().cpu().numpy()
        sf.write(f"{OUT}/{name}_s{i}.wav", audio, model.sr)
        record(name, i, secs, len(audio) / model.sr)


# ---------- 1) chatterbox-egyptian-v0 ----------
try:
    print("\n[1] oddadmix/chatterbox-egyptian-v0")
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    ckpt = snapshot_download("oddadmix/chatterbox-egyptian-v0")
    t = time.perf_counter()
    m = ChatterboxMultilingualTTS.from_checkpoint(str(ckpt) + "/", DEVICE)
    print(f"  loaded in {time.perf_counter() - t:.1f}s")
    run_chatterbox("chatterbox-egyptian", m, temperature=0.8, cfg_weight=0.5, exaggeration=0.5)
    del m; free()
except Exception as e:
    print("  FAILED:", repr(e))

# ---------- 2) NAMAA-Egyptian-TTS ----------
try:
    print("\n[2] NAMAA-Space/NAMAA-Egyptian-TTS")
    from chatterbox import mtl_tts
    from safetensors.torch import load_file
    ckpt = snapshot_download("NAMAA-Space/NAMAA-Egyptian-TTS")
    t = time.perf_counter()
    m = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
    m.t3.load_state_dict(load_file(f"{ckpt}/t3_mtl23ls_v2.safetensors", device=DEVICE))
    m.t3.to(DEVICE).eval()
    print(f"  loaded in {time.perf_counter() - t:.1f}s")
    run_chatterbox("namaa-egyptian", m)
    del m; free()
except Exception as e:
    print("  FAILED:", repr(e))

# ---------- 3) tiny-voca-arabic (ONNX, CPU) ----------
try:
    print("\n[3] oddadmix/tiny-voca-arabic")
    import onnxruntime as ort
    mdir = snapshot_download("oddadmix/tiny-voca-arabic")
    # the text front-end (tiny_voca_ar + catt_tashkeel) lives in the demo Space, not in the model repo
    space = snapshot_download("oddadmix/tiny-voca-arabic", repo_type="space")
    sys.path.insert(0, space)
    from tiny_voca_ar.numbers import expand_numbers
    from tiny_voca_ar.text import phonemize
    sess = ort.InferenceSession(f"{mdir}/onnx/model.onnx", providers=["CPUExecutionProvider"])
    one = lambda v: np.array([v], dtype=np.float32)

    def tv(text):
        ph = phonemize(expand_numbers(text))
        audio, _ = sess.run(None, {
            "tokens": np.array([ph.ids], dtype=np.int64), "stress": np.array([ph.stress], dtype=np.int64),
            "voice": np.array([0], dtype=np.int64), "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)})
        return audio[0]

    tv("تجربة")  # warm-up
    for i, s in enumerate(SENTENCES, 1):
        t = time.perf_counter(); a = tv(s); secs = time.perf_counter() - t
        sf.write(f"{OUT}/tiny-voca_s{i}.wav", a, 24000)
        record("tiny-voca", i, secs, len(a) / 24000)
except Exception as e:
    print("  FAILED:", repr(e))

# ---------- 4) Piper (optional) ----------
try:
    print("\n[4] Piper ar_JO-kareem-medium")
    from piper import PiperVoice
    pdir = snapshot_download("rhasspy/piper-voices", allow_patterns=["ar/ar_JO/kareem/medium/*"])
    onnx = f"{pdir}/ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx"
    v = PiperVoice.load(onnx, config_path=onnx + ".json")
    name = "piper-" + os.path.basename(onnx).replace(".onnx", "")
    for i, s in enumerate(SENTENCES, 1):
        p = f"{OUT}/{name}_s{i}.wav"
        t = time.perf_counter()
        with wave.open(p, "wb") as w:
            v.synthesize_wav(s, w)
        secs = time.perf_counter() - t
        with wave.open(p) as w:
            record(name, i, secs, w.getnframes() / w.getframerate())
except Exception as e:
    print("  FAILED:", repr(e))

# ---------- summary ----------
print(f"\nDone on {DEVICE}. Files in {OUT}")
print("model                    sent  gen_s  audio_s  RTF   (RTF < 1 = faster than real time)")
for m, i, s, a, r in RESULTS:
    print(f"{m:24s} s{i}   {s:6.2f}  {a:6.2f}  {r:5.2f}")
