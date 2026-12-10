# MaAI-NodDet

**Nod detection** from video and speech — **real time** for conversational AI, **offline** for annotation.

<img src="https://huggingface.co/Taiga-Mori/maai-head-nod-detector-ja/resolve/main/assets/demo.gif" width="880" alt="Demo of the online detector">

MaAI-NodDet detects the head nods of a person in a conversation.
- **Inputs.** The person's head motion in a camera video and, optionally, the person's own voice and the partner's voice.
- **Online detector.** Decides every 40 ms whether the person is nodding right now, without looking ahead. Spoken dialogue systems and robots can react to a user's nod as it happens.
- **Offline detector.** Sees the whole recording and marks every nod, as ELAN (`.eaf`) and CSV files for a first-pass annotation.
- **Light.** Both detectors are small (2 M parameters) and run on a CPU.

MaAI-NodDet is part of the [MaAI](https://github.com/MaAI-Kyoto/MaAI) family.

## Install

```bash
pip install maai-noddet
pip install "maai-noddet[mic]"   # with microphone input (sounddevice)
```

The models are downloaded automatically on first use from [Hugging Face](https://huggingface.co/Taiga-Mori/maai-head-nod-detector-ja).

## Use

```bash
maai-noddet annotate interview.mp4 --self-audio interview_mic.wav   # -> interview.nod.eaf, interview.nod.csv
maai-noddet serve                                                   # -> http://localhost:8765 (browser demo)
```

```python
from maai_noddet import NodDetector, NodInput

det = NodDetector(model="online", lang="ja", video=NodInput.Camera(0), audio_self=NodInput.Mic())
det.start()
while True:
    result = det.get_result()      # one result every 40 ms
    if result["event"]:            # {"type": "nod_start", "t": 12.48, "p": 0.83} / {"type": "nod_end", ...}
        print(result["event"])
```

See the [GitHub repository](https://github.com/MaAI-Kyoto/MaAI-NodDet) for the full documentation ([日本語](https://github.com/MaAI-Kyoto/MaAI-NodDet/blob/main/README_JP.md)): the server and event protocol, the annotation CLI, Docker, the models and their evaluation, and how to cite.

## License

MIT. The models on Hugging Face are also MIT. MaAI-NodDet downloads the MediaPipe Face Landmarker (Apache-2.0) and the Mimi speech encoder (CC BY 4.0).
