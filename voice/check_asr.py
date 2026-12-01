"""Transcribe wavs with Breeze-ASR-25 (Taiwanese Mandarin + English code-switching)
to check that the spoken words match the input text.

  .venv-voxcpm/Scripts/python check_asr.py smoke_1.wav smoke_2.wav ...
"""
import sys

import librosa
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

sys.stdout.reconfigure(encoding="utf-8")

MODEL_ID = "MediaTek-Research/Breeze-ASR-25"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True).to("cuda")
asr = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
               feature_extractor=processor.feature_extractor, torch_dtype=dtype, device="cuda")

for path in sys.argv[1:]:
    audio, _ = librosa.load(path, sr=16000, mono=True)
    out = asr({"raw": audio, "sampling_rate": 16000}, generate_kwargs={"language": "zh", "task": "transcribe"})
    print(path, "=>", out["text"].strip())
