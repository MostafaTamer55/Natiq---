# Natiq - self-hosted Arabic TTS with Piper (MIT voices, CPU only, no internet at runtime)
# pip install piper-tts
# Voice files (.onnx + .onnx.json): kareem from https://huggingface.co/rhasspy/piper-voices/tree/main/ar/ar_JO ;
#   SA_dii / SA_miro_V2 from https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models (vits-piper-ar_JO-*.tar.bz2)
#   e.g. ar_JO-SA_miro_V2-high  or  ar_JO-kareem-medium
# Piper diacritizes Arabic automatically (built-in tashkeel), so plain text works.
import wave
from piper import PiperVoice

VOICE = "ar_JO-SA_miro_V2-high.onnx"   # change to the voice you like best
voice = PiperVoice.load(VOICE, config_path=VOICE + ".json")  # load once at server start

def speak(text: str, out_path: str = "out.wav") -> str:
    with wave.open(out_path, "wb") as w:
        voice.synthesize_wav(text, w)
    return out_path

if __name__ == "__main__":
    print(speak("صباح الخير، إزيك النهارده؟"))
