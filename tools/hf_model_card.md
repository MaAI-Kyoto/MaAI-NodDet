---
license: mit
language:
- ja
library_name: pytorch
tags:
- head-nod-detection
- nonverbal-behavior
- multimodal
- spoken-dialogue-systems
- annotation
- maai
---

# MaAI head-nod detector (Japanese)

Nod detection from video and speech, for [MaAI-NodDet](https://github.com/MaAI-Kyoto/MaAI-NodDet).
The models detect the head nods of one person in a conversation.

<p align="center">
<img src="assets/demo.gif" width="880" alt="Demo of the online detector">
<br>
<sub>Output of the online detector (no lookahead) on a recorded video. The face is replaced with a synthetic face.</sub>
</p>

| File | Detector | Use |
|---|---|---|
| `nod_det_online_mimi_state_dict_jp_25hz_8000msec.pt` | causal: decides every 40 ms without looking ahead | real-time detection in dialogue systems (`NodDetector`, `maai-noddet serve`) |
| `nod_det_offline_mimi_state_dict_jp_25hz_60000msec.pt` | sees the whole recording | annotation aid, output as ELAN / CSV (`NodAnnotator`, `maai-noddet annotate`) |

MaAI-NodDet downloads these files automatically. Install it with:

```bash
pip install maai-noddet
```

then use one of the two commands:

```bash
maai-noddet annotate video.mp4 --self-audio voice.wav   # offline -> video.nod.eaf, video.nod.csv
maai-noddet serve                                       # online  -> http://localhost:8765
```

## Model

**Inputs.**
- **Head motion (25 Hz).** Head rotation and five face landmarks from MediaPipe Face Landmarker, the head position fitted from them, and dense optical flow (OpenCV DIS) around the face.
- **Speech (12.5 Hz, optional).** The person's own voice and the partner's voice, each encoded by the frozen [Mimi](https://huggingface.co/kyutai/mimi) encoder.

**Architecture.**
- The head frames attend to both speech streams, followed by a 4-layer Conformer (d = 128).
- About 2.0 M parameters, without the Mimi encoder.
- The online model attends to the past 8 s only. The offline model attends to the whole 60 s window.

**Output.** A nod probability for every frame (25 Hz).

**Speech language.** The speech encoders were trained on Japanese only. Without speech, the models work from video alone.

## Training data

Both models were trained on two Japanese corpora:
- **Ours**: our two-party casual conversations in Japanese (not yet published);
- **Chiba**: the Chiba University 3-party Conversation Corpus (千葉大３人会話コーパス; Den and Enomoto, 2007, [doi:10.1002/9780470512470.ch17](https://doi.org/10.1002/9780470512470.ch17)).

Training and test sets share no speaker and no conversation. The epoch was chosen on the development sets of the two corpora.

## Evaluation

The table gives event F1 at a threshold of 0.5 on held-out test conversations. After the frame-wise output is smoothed by a majority vote, a detected nod counts as correct if it overlaps an annotated nod.

| Test set | Online, video | Online, video + speech | Offline, video | Offline, video + speech |
|---|---|---|---|---|
| Ours (Japanese, two-party) | 0.857 | 0.863 | 0.880 | 0.884 |
| Chiba (Japanese, three-party) | 0.729 | 0.734 | 0.757 | 0.759 |

<img src="assets/performance.png" width="720" alt="Event F1 of the online and offline models">

**Speed.** The online model runs in about 18 ms per frame on a desktop CPU (Intel Core i5-14600, 4 threads), including face tracking and optical flow.

## Limitations

- **One person per video.** The person should be filmed roughly from the front.
- **Speech channels.** Speech must come from each person's own microphone channel. A room microphone that mixes the speakers differs from the training data; use video only then.
- **Other languages.** For languages other than Japanese, use video only.
- **Cultural transfer.** The models were trained on Japanese conversations. How people nod differs between cultures and situations, so check the output on your own data.

## Citation

- **MaAI-NodDet.** The paper on the models and their evaluation: *coming soon* 🚧
- **Ours.** Our two-party casual conversations in Japanese: *coming soon* 🚧
- **Chiba University 3-party Conversation Corpus.** The corpus comes with nod annotations for session 2 only. The nods in sessions 1 and 3 were annotated by Mori et al. (2025). If you use these models, please cite both Den and Enomoto (2007), the corpus, and Mori et al. (2025), *Structure of Nods in Conversation*, PLOS ONE, the nod annotations of sessions 1 and 3.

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

## License

The model weights are released under the MIT License.
- The Mimi encoder, which the models use as is, is licensed under CC BY 4.0.
- The MediaPipe Face Landmarker is licensed under Apache-2.0.

## 日本語

[MaAI-NodDet](https://github.com/MaAI-Kyoto/MaAI-NodDet) の日本語用の頷き検出モデルです。
- **2 つのモデル**
  - `nod_det_online_mimi_state_dict_jp_25hz_8000msec.pt` は、リアルタイム用の因果的なモデルです。
  - `nod_det_offline_mimi_state_dict_jp_25hz_60000msec.pt` は、録画全体を見るアノテーション補助用のモデルです。
- **学習データ**：我々の 2 者雑談データ（未発表）と千葉大３人会話コーパス（伝・榎本, 2007, [doi:10.1002/9780470512470.ch17](https://doi.org/10.1002/9780470512470.ch17)）で学習しました。
- **引用**：論文と我々の 2 者雑談データは *coming soon* 🚧 です。千葉大３人会話コーパスで元から頷きのアノテーションが付いているのはセッション 2 だけで、セッション 1 と 3 は Mori ら (2025) がアノテーションしました。モデルを使う場合は、伝・榎本 (2007) と Mori ら (2025)「Structure of Nods in Conversation」(PLOS ONE) を引用してください（BibTeX は上の Citation にあります）。
- **ライセンス**：MIT です。
