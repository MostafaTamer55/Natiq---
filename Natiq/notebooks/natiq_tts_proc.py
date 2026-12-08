"""
natiq_tts_proc.py - runs VoiceTut in its OWN process, so the camera loop and the voice
don't fight over Python (the GIL). Used by live_cell_voicetut.py; you don't run it yourself.
Errors from this process don't show in the notebook, so they are written to natiq_tts_proc.log
next to this file.
"""
import os, sys, time, traceback

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "natiq_tts_proc.log")


def _log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def run(req_q, res_q, speaker, steps, warm_path):
    open(LOG, "w").close()
    try:
        _log(f"start, python {sys.executable}")
        import torch
        _log(f"torch {torch.__version__} cuda={torch.cuda.is_available()}")
        from voicetut_tts import VoiceTutTTS
        _log("loading model...")
        tts = VoiceTutTTS.from_pretrained("mohammedaly22/VoiceTut-TTS")
        _log("model loaded, warm-up...")
        tts.synthesize("أهلاً", speaker=speaker, output=warm_path, num_step=steps)
        _log("ready")
        res_q.put(("ready", None, None, 0.0))
    except Exception:
        tb = traceback.format_exc(); _log(tb)
        res_q.put(("error", None, tb, 0.0)); return
    while True:
        item = req_q.get()
        if item is None:
            break
        text, path = item
        t = time.perf_counter()
        try:
            tts.synthesize(text, speaker=speaker, output=path, num_step=steps)
            res_q.put(("done", text, path, time.perf_counter() - t))
        except Exception as e:
            _log(traceback.format_exc())
            res_q.put(("error", text, repr(e), 0.0))
