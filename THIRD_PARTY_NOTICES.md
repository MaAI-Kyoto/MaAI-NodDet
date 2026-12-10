# Third-party notices

The source code of MaAI-NodDet is released under the MIT License ([LICENSE](LICENSE)). This document lists the
third-party software and models it uses. See each distributor for the full license text.

Checked on 2026-12-10.

## Models downloaded at run time

These are not part of this repository. They are downloaded on first use.

| Model | License | Used for |
|---|---|---|
| MediaPipe Face Landmarker (`face_landmarker.task`, Google) | Apache-2.0 | head pose and face landmarks of every frame |
| Mimi (`kyutai/moshiko-pytorch-bf16`, Kyutai) | CC BY 4.0 | speech encoder (frozen); MaAI-NodDet uses Mimi as is and adds a separate downstream model |

## MaAI-NodDet models

The trained nod detectors (`offline`, `online`) are distributed separately from the code, on Hugging Face
([Taiga-Mori/maai-head-nod-detector-ja](https://huggingface.co/Taiga-Mori/maai-head-nod-detector-ja)), under the
MIT License.
- The released models were trained on our two-party casual conversations in Japanese (not yet published) and the
  Chiba University 3-party Conversation Corpus (Den and Enomoto, 2007).

## Python packages

All required packages use permissive licenses.

| Package | License |
|---|---|
| PyTorch | BSD-3-Clause |
| NumPy, SciPy | BSD-3-Clause |
| mediapipe | Apache-2.0 |
| opencv-python-headless | Apache-2.0 |
| PyAV (`av`) | BSD-3-Clause; the PyPI wheels include FFmpeg under the LGPL |
| moshi | MIT |
| huggingface_hub | Apache-2.0 |
| aiohttp | Apache-2.0 |
| soundfile | BSD-3-Clause |
| Pillow | MIT-CMU |
| sounddevice (optional, microphone input) | MIT |
| matplotlib (optional, figures) | PSF-based (matplotlib license) |

## Logo

The MaAI logo (`docs/img/maai-logo*.png`, `src/maai_noddet/web/logo.png`) belongs to the MaAI project
([MaAI-Kyoto/MaAI](https://github.com/MaAI-Kyoto/MaAI)).
