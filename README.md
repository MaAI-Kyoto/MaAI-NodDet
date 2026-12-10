<p align="center">
<img src="docs/img/maai-logo.png" width="260" alt="MaAI">
</p>

<h1>
<p align="center">MaAI-NodDet</p>
</h1>

<p align="center"><b>Nod detection</b> from video and speech — <b>real time</b> for conversational AI, <b>offline</b> for annotation</p>
<p align="center">
📄 README: <a href="README.md">English</a> | <a href="README_JP.md">Japanese (日本語)</a>
<br>
🤗 Models: <a href="https://huggingface.co/maai-kyoto/nod_det_jp">maai-kyoto/nod_det_jp</a>
<br>
📦 PyPI: <a href="https://pypi.org/project/maai-noddet/">maai-noddet</a>
</p>

<p align="center">
<img src="docs/img/demo.gif" width="880" alt="Demo of the online detector">
<br>
<sub>Output of the online detector (no lookahead) on a recorded video. The face is replaced with a synthetic face.</sub>
</p>

<b>MaAI-NodDet</b> detects the head nods of a person in a conversation.
- **Inputs.** It looks at the person's head motion in a camera video. It can also listen to the person's own voice and to the conversation partner's voice.
- **Two detectors.**
  - **Online detector.** Decides every 40 ms whether the person is nodding right now, without looking ahead. Spoken dialogue systems and robots can react to a user's nod as it happens.
  - **Offline detector.** Sees the whole recording and marks every nod. You can import its output into [ELAN](https://archive.mpi.nl/tla/elan) as a first-pass annotation.
- **Light.** Both detectors are small (2 M parameters) and run on a CPU.

MaAI-NodDet is part of the [MaAI](https://github.com/MaAI-Kyoto/MaAI) family. MaAI *generates* the listening behaviors of a system, nods among them. MaAI-NodDet *perceives* the nods of the user.

<br>

## 🆕 Update

- v0.1.1: the models moved to [maai-kyoto/nod_det_jp](https://huggingface.co/maai-kyoto/nod_det_jp) and their files were renamed after the other MaAI models (December 2026)
- First release: offline and online Japanese models, annotation CLI, WebSocket server with a browser demo, Docker (December 2026)

<br>

## 🚀 Getting Started

```bash
pip install maai-noddet
pip install "maai-noddet[mic]"   # with microphone input (NodInput.Mic)
```

> 💡 **Note:** Install the PyTorch build that matches your machine first if you want to use a GPU. The detectors themselves run fine on a CPU.

The models are downloaded automatically on first use from [Hugging Face](https://huggingface.co/maai-kyoto/nod_det_jp). So are the MediaPipe face model (Apache-2.0) and the Mimi speech encoder (CC BY 4.0).

**Annotate a recording** (offline detector, writes `interview.nod.eaf` and `interview.nod.csv`):

```bash
maai-noddet annotate interview.mp4 --self-audio interview_mic.wav
```

**Detect nods in real time** (online detector; open http://localhost:8765 for the browser demo):

```bash
maai-noddet serve
```

**Use it from Python** (MaAI style):

```python
from maai_noddet import NodDetector, NodInput, NodOutput

det = NodDetector(model="online", lang="ja", video=NodInput.Camera(0), audio_self=NodInput.Mic())
bar = NodOutput.ConsoleBar()

det.start()
while True:
    result = det.get_result()      # one result every 40 ms
    bar.update(result)
    if result["event"]:            # {"type": "nod_start", "t": 12.48, "p": 0.83} / {"type": "nod_end", ...}
        print(result["event"])
```

<br>

## 🧭 How it works

```mermaid
flowchart LR
  V["camera video<br/>(one person)"] --> F["<b>head motion</b> · 25 Hz<br/>MediaPipe head pose and face landmarks<br/>+ dense optical flow (DIS)"]
  A1["own voice<br/>(optional)"] --> M["<b>speech</b> · 12.5 Hz<br/>Mimi encoder (frozen)"]
  A2["partner's voice<br/>(optional)"] --> M
  F --> C["<b>Conformer</b><br/>head frames attend to<br/>both speech streams"]
  M --> C
  C --> P["nod probability<br/>per frame"]
  P --> E1["online: nod_start / nod_end events"]
  P --> E2["offline: nod segments → ELAN / CSV"]
```

- **Head motion.** The head motion comes from two sources:
  - MediaPipe Face Landmarker: head rotation, five face landmarks and the head position fitted from them.
  - Dense optical flow: on a crop around the face, and on a box that follows the head.
- **Speech.** The speech of the person and of the partner is encoded by [Mimi](https://huggingface.co/kyutai/mimi), the same encoder as in MaAI's `normal-ver2` models.
- **Fusion.** The head frames attend to both speech streams. The whole network then decides frame by frame.
- **Online vs. offline.** The two detectors share the architecture:
  - The online detector only attends to the past 8 s, so it can run in real time.
  - The offline detector sees the whole recording (in 60 s windows), which makes its nod boundaries more accurate.
- **Speech is optional.** Without speech, both detectors work from the video alone and lose little accuracy. Speech mainly helps to reject head movements that are not nods.

<br>

## 🧩 Models

| Name | Use | Input | Language of the speech |
|---|---|---|---|
| `online` | real time (`NodDetector`, `maai-noddet serve`) | video, optional own / partner speech | Japanese |
| `offline` | annotation (`NodAnnotator`, `maai-noddet annotate`) | video, optional own / partner speech | Japanese |

**Training data.** Both models were trained on two Japanese corpora:
- **Ours**: our two-party casual conversations in Japanese (not yet published);
- **Chiba**: the Chiba University 3-party Conversation Corpus (千葉大３人会話コーパス; Den and Enomoto, 2007, [doi:10.1002/9780470512470.ch17](https://doi.org/10.1002/9780470512470.ch17)).

**Performance.** The numbers below are event F1 on held-out conversations, at a threshold of 0.5. After the frame-wise output is smoothed by a majority vote, a detected nod counts as correct if it overlaps an annotated nod.
- The speakers and conversations of the test sets were not used in training.

| Test set | Online, video | Online, video + speech | Offline, video | Offline, video + speech |
|---|---|---|---|---|
| Ours (Japanese, two people) | 0.857 | 0.863 | 0.880 | 0.884 |
| Chiba (Japanese, three people) | 0.729 | 0.734 | 0.757 | 0.759 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/performance_dark.png">
  <img src="docs/img/performance.png" alt="Event F1 of the online and offline models" width="720">
</picture>

**Speed.** The online detector takes about 18 ms per frame on a desktop CPU (Intel Core i5-14600, 4 threads): 10 ms for the face and the optical flow, 8 ms for the network. Frames arrive every 40 ms, so this keeps up with the camera. The offline detector processes a 1080p video at about twice real time on a CPU.

**Requirements on the input.**
- **One person per video.** The first face MediaPipe finds is used.
- **Framing.** Record the person roughly from the front, as in a video call. The head should be clearly visible.
- **Speech channels.** Give each person's own microphone channel: a headset, a lapel microphone, or a separate track of a recording. A room microphone that mixes both speakers is not what the models were trained on. In that case, run on video only.
- **Language.** The speech part of these models was trained on Japanese only. For other languages, run on video only.

<br>

## 📝 Annotation CLI (offline)

```bash
maai-noddet annotate VIDEO [VIDEO ...] [--self-audio WAV[:CH]] [--partner-audio WAV[:CH]] \
                     [--format eaf,csv] [--out-dir DIR] [--threshold 0.5] [--tier nod]
```

**Outputs.** The command writes `<video name>.nod.eaf` and `<video name>.nod.csv` next to the video:
- Use `--out-dir` to write them elsewhere.
- Use `--format eaf` or `--format csv` for only one of them. The default is both.

**ELAN.** The `.eaf` file has one tier (`--tier`, default `nod`), with the value `nod` on every detected segment. It links the video, so ELAN opens both together. Add the tier to your own annotation with *File → Merge Transcriptions*.

**CSV.** The `.csv` file has one row per nod:

```
tier,start,end,duration,score
nod,12.433,12.900,0.467,0.912
```

`score` is the highest nod probability inside the segment. It is a ranking score, not a calibrated probability: sort by it to review the uncertain detections first.

**Speech.**
- `--self-audio` is the person's own voice; `--partner-audio` is the partner's voice.
- `file.wav:1` takes channel 1 of a multi-channel file.
- If the audio starts before the video, give the difference with `--audio-offset SECONDS`.

**Thresholds.** A lower `--threshold` (e.g. 0.3) finds more nods at the cost of more false detections. This suits an annotator who checks every segment anyway.

**Probabilities.** `--save-probabilities` also writes the 25 Hz nod probability (`.prob.npy`). You can then re-threshold without running the model again.

<br>

## 🌐 Real-time server (online)

```bash
maai-noddet serve [--host 127.0.0.1] [--port 8765] [--device cpu] [--tcp-port 50007]
```

The server runs the online detector for one person. It has four endpoints:

| Endpoint | What it does |
|---|---|
| `GET /` | browser demo |
| `GET /api/info` | model, device, languages, thresholds |
| `WS /ws/stream` | a client sends camera frames and audio, and gets a result for every frame |
| `WS /ws/events` | any number of clients (e.g. your dialogue manager) receive the events; `?all=1` also sends every per-frame result |

**Browser demo.** Open http://localhost:8765, allow the camera (and the microphone), and nod. The page shows:
- the nod probability of the last 20 s;
- the events exactly as `/ws/events` publishes them;
- sliders for the event thresholds.

Browsers give camera access only to `http://localhost` and `https` pages:
- On a remote server, forward the port: `ssh -L 8765:localhost:8765 server`.
- Or serve over TLS: `--host 0.0.0.0 --cert cert.pem --key key.pem`.

**Server-side camera.** `--camera 0 [--mic]` makes the server read its own camera and microphone. It then only publishes to `/ws/events` and the TCP port.

**Events.** The server sends JSON events:

```json
{"type": "nod_start", "t": 12.48, "p": 0.83}
{"type": "nod_end", "t": 12.96, "start": 12.48, "duration": 0.48, "peak": 0.91}
```

- `t` is in seconds since the stream started, on the clock of the frames the client sent.
- `nod_start` is sent on the first frame whose probability reaches `--on` (default 0.5).
- `nod_end` is sent once the probability has stayed below `--off` (default 0.4) for `--hold` seconds (default 0.12).
- With `--tcp-port`, the same events also go out as JSON lines over TCP, as with MaAI's `TCPTransmitter`.

**Streaming protocol** (`/ws/stream`, binary messages, little endian):

| Message | Layout |
|---|---|
| camera frame (every 40 ms) | `0x01` · float64 capture time in s · JPEG |
| own voice | `0x02` · uint32 sample rate · float32 mono PCM |
| partner's voice | `0x03` · uint32 sample rate · float32 mono PCM |
| reset (text) | `{"type": "reset", "lang": "ja"}` |
| thresholds (text) | `{"type": "thresholds", "on": 0.5, "off": 0.4, "hold": 0.12}` |

[examples/stream_client.py](examples/stream_client.py) streams a video file this way. [examples/event_client.py](examples/event_client.py) listens to the events.

<br>

## 🐳 Docker

```bash
docker compose up                                        # server + browser demo on http://localhost:8765 (CPU)
docker compose run --rm noddet annotate /data/a.mp4 --self-audio /data/a.wav
```

**Volumes.**
- `./data` is mounted as `/data`; the CLI writes its outputs next to the input files.
- Downloads (models, MediaPipe, Mimi) are kept in the `noddet-cache` volume.

**GPU image.** Build with a CUDA build of PyTorch:

```bash
docker compose build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
```

<br>

## 💡 Examples

- Online
  - [From a local camera (and microphone)](examples/online_camera.py) 🎥🎤
  - [From a video file played as a live camera](examples/online_video_file.py) 🎞️
  - [Streaming a video file to the server](examples/stream_client.py) 🌐
  - [Receiving the events in a dialogue system](examples/event_client.py) 🌐
- Offline
  - [Annotation from Python](examples/annotate.py) 📝

<br>

## 📚 Publication

**MaAI-NodDet.** The paper on the models and their evaluation: *coming soon* 🚧

**Ours.** Our two-party casual conversations in Japanese, one of the two training sets: *coming soon* 🚧

**Chiba University 3-party Conversation Corpus.** The other training set. The corpus comes with nod annotations for session 2 only. The nods in sessions 1 and 3 were annotated by Mori et al. (2025). If you use the models, please cite both:
- Den and Enomoto (2007), the corpus;
- Mori et al. (2025), *Structure of Nods in Conversation*, PLOS ONE, the nod annotations of sessions 1 and 3.

```bibtex
@incollection{den2007chiba,
  author    = {Yasuharu Den and Mika Enomoto},
  title     = {A Scientific Approach to Conversational Informatics: Description, Analysis, and Modeling of Human Conversation},
  booktitle = {Conversational Informatics: An Engineering Approach},
  editor    = {Toyoaki Nishida},
  publisher = {Wiley},
  pages     = {305--330},
  year      = {2007},
  doi       = {10.1002/9780470512470.ch17}
}

@article{mori2025structure,
  author  = {Taiga Mori and Yasuharu Den and Kristiina Jokinen},
  title   = {Structure of Nods in Conversation},
  journal = {PLOS ONE},
  volume  = {20},
  number  = {5},
  pages   = {e0323448},
  year    = {2025},
  doi     = {10.1371/journal.pone.0323448}
}
```

<br>

## 📝 License

**Code.** The source code in this repository is licensed under the [MIT License](LICENSE).

**Models.** The trained models on Hugging Face are also released under the MIT License.

**Third parties.** MaAI-NodDet downloads and uses:
- MediaPipe Face Landmarker (Apache-2.0);
- the [Mimi](https://huggingface.co/kyutai/mimi) encoder (CC BY 4.0), used as is and combined with a separate downstream model.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
