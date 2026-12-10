<p align="center">
<img src="docs/img/maai-logo.png" width="260" alt="MaAI">
</p>

<h1>
<p align="center">MaAI-NodDet</p>
</h1>

<p align="center">映像と音声から<b>頷き</b>を検出 — 対話システム向けの<b>リアルタイム</b>版と、アノテーション向けの<b>オフライン</b>版</p>
<p align="center">
📄 README: <a href="README.md">English</a> | <a href="README_JP.md">Japanese (日本語)</a>
<br>
🤗 モデル: <a href="https://huggingface.co/maai-kyoto/nod_det_jp">maai-kyoto/nod_det_jp</a>
<br>
📦 PyPI: <a href="https://pypi.org/project/maai-noddet/">maai-noddet</a>
</p>

<p align="center">
<img src="docs/img/demo.gif" width="880" alt="オンライン版のデモ">
<br>
<sub>録画した動画にオンライン版（先読みなし）をかけた出力です。顔は合成した顔に置き換えています。</sub>
</p>

<b>MaAI-NodDet</b> は、会話中の人の頷きを検出するソフトウェアです。
- **入力**：カメラ映像に映った頭の動きを見ます。本人の声と会話相手の声も、あれば使います。
- **2 つの検出器**
  - **オンライン版**：40 ms ごとに、いま頷いているかを未来を見ずに判定します。音声対話システムやロボットが、ユーザーの頷きにその場で反応できます。
  - **オフライン版**：録画全体を見て頷きの区間を出します。[ELAN](https://archive.mpi.nl/tla/elan) に読み込めるので、アノテーションの下書きに使えます。
- **軽量**：どちらも 200 万パラメータ程度の小さなモデルで、CPU で動きます。

MaAI-NodDet は [MaAI](https://github.com/MaAI-Kyoto/MaAI) の一部です。MaAI は、頷きを含むシステム側の聞き手行動を*生成*します。MaAI-NodDet は、ユーザー側の頷きを*知覚*します。

<br>

## 🆕 更新情報

- v0.1.1：モデルを [maai-kyoto/nod_det_jp](https://huggingface.co/maai-kyoto/nod_det_jp) に移し、ファイル名をほかの MaAI のモデルに揃えました（2026 年 12 月）
- 初版を公開：日本語のオフライン版・オンライン版モデル、アノテーション用の CLI、ブラウザのデモ付きの WebSocket サーバー、Docker（2026 年 12 月）

<br>

## 🚀 はじめに

```bash
pip install maai-noddet
pip install "maai-noddet[mic]"   # マイク入力（NodInput.Mic）も使う場合
```

> 💡 **注意：** GPU を使う場合は、先に環境に合った PyTorch を入れてください。検出器自体は CPU で十分に動きます。

モデルは、初めて使うときに [Hugging Face](https://huggingface.co/maai-kyoto/nod_det_jp) から自動でダウンロードされます。MediaPipe の顔モデル（Apache-2.0）と Mimi 音声エンコーダ（CC BY 4.0）も同様です。

**録画をアノテーションする**（オフライン版。`interview.nod.eaf` と `interview.nod.csv` を出力）：

```bash
maai-noddet annotate interview.mp4 --self-audio interview_mic.wav
```

**リアルタイムに検出する**（オンライン版。http://localhost:8765 を開くとブラウザのデモ）：

```bash
maai-noddet serve
```

**Python から使う**（MaAI と同じ書き方）：

```python
from maai_noddet import NodDetector, NodInput, NodOutput

det = NodDetector(model="online", lang="ja", video=NodInput.Camera(0), audio_self=NodInput.Mic())
bar = NodOutput.ConsoleBar()

det.start()
while True:
    result = det.get_result()      # 40 ms ごとに 1 つ
    bar.update(result)
    if result["event"]:            # {"type": "nod_start", "t": 12.48, "p": 0.83} / {"type": "nod_end", ...}
        print(result["event"])
```

<br>

## 🧭 仕組み

```mermaid
flowchart LR
  V["カメラ映像<br/>（1 人）"] --> F["<b>頭の動き</b> · 25 Hz<br/>MediaPipe の頭部姿勢と顔の特徴点<br/>＋ オプティカルフロー（DIS）"]
  A1["本人の声<br/>（任意）"] --> M["<b>音声</b> · 12.5 Hz<br/>Mimi エンコーダ（固定）"]
  A2["相手の声<br/>（任意）"] --> M
  F --> C["<b>Conformer</b><br/>頭の動きの各フレームが<br/>両者の音声を参照"]
  M --> C
  C --> P["フレームごとの<br/>頷き確率"]
  P --> E1["オンライン：nod_start / nod_end イベント"]
  P --> E2["オフライン：頷き区間 → ELAN / CSV"]
```

- **頭の動き**：2 つの情報源から取ります。
  - MediaPipe Face Landmarker：頭の回転、顔の 5 点、その 5 点から推定した頭の位置。
  - オプティカルフロー：顔の周りの切り出しと、頭を追う枠の 2 か所で計算。
- **音声**：本人と相手の声は [Mimi](https://huggingface.co/kyutai/mimi) で符号化します。MaAI の `normal-ver2` と同じエンコーダです。
- **統合**：頭の動きの各フレームが両者の音声を参照し、ネットワーク全体がフレームごとに判定します。
- **オンライン版とオフライン版**：構造は同じです。
  - オンライン版は過去 8 秒だけを見るので、リアルタイムに動きます。
  - オフライン版は録画全体（60 秒単位の窓）を見るので、区間の境界がより正確です。
- **音声は任意**：音声がなくても映像だけで動き、精度の低下はわずかです。音声は主に、頷きではない頭の動きを除くのに効きます。

<br>

## 🧩 モデル

| 名前 | 用途 | 入力 | 音声の言語 |
|---|---|---|---|
| `online` | リアルタイム（`NodDetector`、`maai-noddet serve`） | 映像、本人・相手の音声（任意） | 日本語 |
| `offline` | アノテーション（`NodAnnotator`、`maai-noddet annotate`） | 映像、本人・相手の音声（任意） | 日本語 |

**学習データ**：どちらのモデルも、日本語の 2 コーパスで学習しました。
- **Ours**：我々の 2 者雑談データ（日本語、未発表）
- **Chiba**：千葉大３人会話コーパス（伝・榎本, 2007, [doi:10.1002/9780470512470.ch17](https://doi.org/10.1002/9780470512470.ch17)）

**性能**：下の表は、学習に使っていない会話でのイベント F1（しきい値 0.5）です。フレームごとの出力を多数決で平滑化したうえで、検出した頷きが正解の頷きと重なれば正解とします。
- テストセットの話者と会話は、学習に使っていません。

| テストセット | オンライン、映像 | オンライン、映像＋音声 | オフライン、映像 | オフライン、映像＋音声 |
|---|---|---|---|---|
| Ours（2 者雑談） | 0.857 | 0.863 | 0.880 | 0.884 |
| Chiba（3 人会話） | 0.729 | 0.734 | 0.757 | 0.759 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/performance_dark.png">
  <img src="docs/img/performance.png" alt="オンライン版とオフライン版のイベント F1" width="720">
</picture>

**速度**：オンライン版は、デスクトップの CPU（Intel Core i5-14600、4 スレッド）で 1 フレーム約 18 ms です。内訳は、顔とオプティカルフローが 10 ms、ネットワークが 8 ms です。フレームは 40 ms ごとに来るので、カメラに追いつけます。オフライン版は、1080p の動画を CPU で実時間の約 2 倍の速さで処理します。

**入力の条件**
- **1 本の動画に 1 人**：MediaPipe が最初に見つけた顔を使います。
- **撮り方**：ビデオ通話のように、おおむね正面から撮ってください。頭がはっきり映っている必要があります。
- **音声のチャンネル**：各人の声は、本人専用のマイクのチャンネルで渡してください（ヘッドセット、ピンマイク、録音の別トラックなど）。2 人の声が混ざる部屋のマイクは、学習時の条件と違います。その場合は映像だけで使ってください。
- **言語**：音声の部分は日本語だけで学習しています。日本語以外では映像だけで使ってください。

<br>

## 📝 アノテーション用 CLI（オフライン版）

```bash
maai-noddet annotate VIDEO [VIDEO ...] [--self-audio WAV[:CH]] [--partner-audio WAV[:CH]] \
                     [--format eaf,csv] [--out-dir DIR] [--threshold 0.5] [--tier nod]
```

**出力**：動画と同じ場所に `<動画名>.nod.eaf` と `<動画名>.nod.csv` を書き出します。
- 別の場所に書き出すときは `--out-dir` を指定します。
- 片方だけ要るときは `--format eaf` または `--format csv` を指定します。既定は両方です。

**ELAN**：`.eaf` には層（ティア）が 1 つあり（`--tier`、既定は `nod`）、検出した区間に値 `nod` が入っています。動画も紐づけてあるので、ELAN で一緒に開けます。自分のアノテーションに加えるときは *File → Merge Transcriptions* を使います。

**CSV**：`.csv` は頷き 1 つにつき 1 行です。

```
tier,start,end,duration,score
nod,12.433,12.900,0.467,0.912
```

`score` は区間内の頷き確率の最大値です。順位付けのための値で、較正された確率ではありません。確信度の低い検出から確認するときに、並べ替えに使ってください。

**音声**
- `--self-audio` は本人の声、`--partner-audio` は相手の声です。
- 複数チャンネルのファイルは `file.wav:1` のようにチャンネルを指定できます。
- 音声が映像より先に始まる場合は、その差を `--audio-offset 秒` で指定します。

**しきい値**：`--threshold` を下げる（例：0.3）と、誤検出は増えますが見逃しが減ります。どうせ全区間を確認するアノテーション作業では、こちらが便利なこともあります。

**確率の保存**：`--save-probabilities` を付けると、25 Hz の頷き確率（`.prob.npy`）も保存します。モデルを動かし直さずに、しきい値だけを変えられます。

<br>

## 🌐 リアルタイムサーバー（オンライン版）

```bash
maai-noddet serve [--host 127.0.0.1] [--port 8765] [--device cpu] [--tcp-port 50007]
```

サーバーは 1 人分のオンライン版を動かします。エンドポイントは 4 つです。

| エンドポイント | 内容 |
|---|---|
| `GET /` | ブラウザのデモ |
| `GET /api/info` | モデル、実行デバイス、言語、しきい値 |
| `WS /ws/stream` | クライアントがカメラのフレームと音声を送り、フレームごとの結果を受け取る |
| `WS /ws/events` | 何台でも（例：対話システムの制御部）イベントを受け取れる。`?all=1` でフレームごとの結果も受け取る |

**ブラウザのデモ**：http://localhost:8765 を開き、カメラ（とマイク）を許可して頷いてください。画面には次のものが出ます。
- 直近 20 秒の頷き確率
- `/ws/events` が配信するのと同じイベント
- イベントのしきい値を変えるスライダー

ブラウザがカメラを使わせるのは、`http://localhost` か `https` のページだけです。
- リモートのサーバーで動かすときは、ポートを転送します：`ssh -L 8765:localhost:8765 server`
- または TLS で配信します：`--host 0.0.0.0 --cert cert.pem --key key.pem`

**サーバー側のカメラ**：`--camera 0 [--mic]` を付けると、サーバー自身のカメラとマイクを読みます。この場合は `/ws/events` と TCP ポートへの配信だけを行います。

**イベント**：サーバーは JSON でイベントを送ります。

```json
{"type": "nod_start", "t": 12.48, "p": 0.83}
{"type": "nod_end", "t": 12.96, "start": 12.48, "duration": 0.48, "peak": 0.91}
```

- `t` はストリーム開始からの秒数で、クライアントが送ったフレームの時計に基づきます。
- `nod_start` は、確率が `--on`（既定 0.5）に達した最初のフレームで送ります。
- `nod_end` は、確率が `--off`（既定 0.4）を下回った状態が `--hold` 秒（既定 0.12）続いたときに送ります。
- `--tcp-port` を付けると、同じイベントを TCP でも 1 行 1 JSON で送ります（MaAI の `TCPTransmitter` と同じ形式）。

**ストリーミングの形式**（`/ws/stream`、バイナリメッセージ、リトルエンディアン）：

| メッセージ | 中身 |
|---|---|
| カメラのフレーム（40 ms ごと） | `0x01` · float64 撮影時刻（秒） · JPEG |
| 本人の声 | `0x02` · uint32 サンプリングレート · float32 モノラル PCM |
| 相手の声 | `0x03` · uint32 サンプリングレート · float32 モノラル PCM |
| リセット（テキスト） | `{"type": "reset", "lang": "ja"}` |
| しきい値（テキスト） | `{"type": "thresholds", "on": 0.5, "off": 0.4, "hold": 0.12}` |

[examples/stream_client.py](examples/stream_client.py) は、この形式で動画ファイルを送る例です。[examples/event_client.py](examples/event_client.py) はイベントを受け取る例です。

<br>

## 🐳 Docker

```bash
docker compose up                                        # サーバーとブラウザのデモ（http://localhost:8765、CPU）
docker compose run --rm noddet annotate /data/a.mp4 --self-audio /data/a.wav
```

**ボリューム**
- `./data` を `/data` として渡します。CLI は入力ファイルと同じ場所に結果を書き出します。
- ダウンロードしたもの（モデル、MediaPipe、Mimi）は `noddet-cache` ボリュームに保存されます。

**GPU 用のイメージ**：CUDA 版の PyTorch でビルドします。

```bash
docker compose build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
```

<br>

## 💡 実装例

- オンライン版
  - [手元のカメラ（とマイク）から](examples/online_camera.py) 🎥🎤
  - [動画ファイルをライブカメラのように再生して](examples/online_video_file.py) 🎞️
  - [動画ファイルをサーバーにストリーミング](examples/stream_client.py) 🌐
  - [対話システムでイベントを受け取る](examples/event_client.py) 🌐
- オフライン版
  - [Python からアノテーション](examples/annotate.py) 📝

<br>

## 📚 論文

**MaAI-NodDet**：モデルと評価を説明する論文は *coming soon* 🚧

**Ours**：学習データの一方である我々の 2 者雑談データ（日本語）も *coming soon* 🚧

**千葉大３人会話コーパス**：学習データのもう一方です。コーパスに元から付いている頷きのアノテーションはセッション 2 だけです。セッション 1 と 3 の頷きは、Mori ら (2025) がアノテーションしました。モデルを使う場合は、次の 2 つを引用してください。
- 伝・榎本 (2007)：コーパス
- Mori ら (2025)「Structure of Nods in Conversation」PLOS ONE：セッション 1 と 3 の頷きのアノテーション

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

## 📝 ライセンス

**コード**：このリポジトリのソースコードは [MIT ライセンス](LICENSE)です。

**モデル**：Hugging Face の学習済みモデルも MIT ライセンスで公開します。

**第三者のソフトウェア**：MaAI-NodDet は次のものをダウンロードして使います。
- MediaPipe Face Landmarker（Apache-2.0）
- [Mimi](https://huggingface.co/kyutai/mimi) エンコーダ（CC BY 4.0）。改変せずに使い、別の後段モデルと組み合わせています。

詳しくは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
