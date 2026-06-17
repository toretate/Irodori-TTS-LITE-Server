# Irodori OpenAI TTS サーバー

[🇺🇸 English](./README.md)

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) 用の OpenAI Text-to-Speech API 互換推論サーバー。

このサーバーは [Irodori-TTS 500M v3 ベースモデル](https://huggingface.co/Aratako/Irodori-TTS-500M-v3) を対象としています。参照音声（リファレンスオーディオ）による声質クローニング、OpenAI スタイルのレスポンスフォーマット、および自動的な長文テキストのチャンク分割（分割合成）に対応しています。

※ ストリーミング合成は実装されていません。リクエストは 1 つの完全な音声レスポンスを返します。

## 機能

- OpenAI 互換の `POST /v1/audio/speech`
- ファイル、`voices.json`、または HTTP アップロードによる参照音声（リファレンスボイス）の利用
- サポートする出力フォーマット：`wav`、`mp3`、`flac`、`opus`、`aac`、`pcm`
- 自動的な長文テキストのチャンク分割
- リクエストごとの動的な LoRA アダプターロード
- Bearer トークンによる任意認証

## 推奨・必須要件

ローカル Python 環境：

- Python 3.10
- uv
- 圧縮音声フォーマット（mp3, opusなど）の処理に必要な FFmpeg

Docker 環境：

- Docker Engine および Docker Compose、あるいは Docker Desktop
- CUDA 推論用：NVIDIA Container Toolkit または Docker Desktop の GPU サポート
- AMD GPU 推論用：ROCm 対応の Docker ホスト

実用的な速度での推論には、CUDA または ROCm に対応した GPU の使用を強く推奨します。

## Lite モード (INT4 量子化)

本サーバーは `Irodori-TTS-Lite` をサポートしており、Diffusion Transformer (DiT) モデルおよび DACVAE コーデックの 4-bit (INT4) 量子化推論を有効にできます。これにより、VRAM 使用量を **1 GB 未満** に大幅に削減できるため、リソースの限られた環境でも動作可能です。

### Lite モードのインストール

Lite モードを使用するには、オプション依存関係である `lite` をインストールする必要があります。

```bash
uv sync --extra cu128 --extra lite
```

#### Windows に関する注意点
Windows 向けには公式の Triton ホイールが提供されていないため、本プロジェクトの `pyproject.toml` では `lite` オプションの依存関係に `triton-windows<3.7` を含めています。このパッケージはデフォルトではインストールされず、`lite` オプションを指定して同期した際のみ Windows 環境にインストールされます。

そのため、Windows 環境でも以下のコマンドを実行するだけで、Triton-Windows のインストールが自動的に処理されます。
```bash
uv sync --extra cu128 --extra lite
```

*注意: Lite モードに必要な Triton は、現在のところ GPU 環境のみをサポートしています。CPU のみの環境では Lite モードはサポートされていません。*

### 設定方法

Lite モードの有効化および設定は、`.env` ファイルに以下の環境変数を設定することで行います。

```env
# Lite モードを有効化 (デフォルト: false)
IRODORI_LITE=true

# 推論に fp16 精度を強制 (推奨、デフォルト: true)
# Triton カーネルの形状チェック制限のために必要です。
IRODORI_LITE_FORCE_FP16=true

# Triton fused カーネルを使用 (デフォルト: true)
IRODORI_LITE_USE_FUSED=true

# DACVAE コーデックを 4-bit 量子化 (デフォルト: false)
# これを有効にするとさらに VRAM を節約できます（約 500 MB 削減されますが、わずかにレイテンシが増加します）。
IRODORI_LITE_CODEC_INT4=false

# 量子化 DiT 重みのチェックポイントパス (デフォルト: hf://kizuna-intelligence/Irodori-TTS-Lite-int4/dit_int4.safetensors)
IRODORI_LITE_CHECKPOINT=hf://kizuna-intelligence/Irodori-TTS-Lite-int4/dit_int4.safetensors
```

`IRODORI_LITE=true` が設定されている場合、サーバーは最初の音声合成リクエストの実行時に、Hugging Face から 4-bit 量子化された重みを自動的にダウンロードします（`IRODORI_LITE_CHECKPOINT` にローカルパスを指定している場合を除く）。

## インストール

```bash
git clone https://github.com/toretate/Irodori-TTS-LITE-Server.git
cd Irodori-TTS-LITE-Server
uv sync --extra cu128
cp .env.example .env
```

使用する PyTorch バックエンドの extra を 1 つ選択して同期します。

```bash
uv sync --extra cu128  # NVIDIA CUDA 12.8
uv sync --extra rocm   # AMD ROCm (Linux)
uv sync --extra cpu    # CPU のみ
```

これらの PyTorch バックエンド extra は排他関係にあります。`cu128` extra は PyTorch の CUDA 12.8 インデックス、`rocm` extra は Linux 上の PyTorch ROCm インデックス、`cpu` extra は Linux/Windows 上の CPU 用 PyTorch インデックスを使用します。

デフォルトでは、サーバーはモデルの初回ロード時に Hugging Face から [`Aratako/Irodori-TTS-500M-v3`](https://huggingface.co/Aratako/Irodori-TTS-500M-v3) を自動的にダウンロードします。ローカルのチェックポイントを使用する場合は、以下のように設定してください。

```bash
IRODORI_CHECKPOINT=/path/to/model.safetensors
```

## 起動方法

```bash
uv run python -m irodori_openai_tts --host 0.0.0.0 --port 8088
```

ROCm 環境での実行時：

```bash
uv run --extra rocm python -m irodori_openai_tts --host 0.0.0.0 --port 8088
```

ヘルスチェックエンドポイントを開いて動作確認します：

```bash
curl http://localhost:8088/health
```

## Docker

まず、`.env` ファイルを作成します：

```bash
cp .env.example .env
```

イメージのビルド時に使用するバックエンドを設定します：

```env
IRODORI_TTS_BACKEND=cu128
```

指定可能な値は `cu128`、`rocm`、`cpu` です。

初回実行時、またはサーバーコードの更新後は、イメージをビルドしてコンテナを強制再作成します：

```bash
docker compose up --build --force-recreate
```

それ以降は、通常通りコンテナを起動します：

```bash
docker compose up
```

NVIDIA GPU 環境で実行する場合は、両方の Compose ファイルを指定してビルド・再作成します：

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build --force-recreate
```

以降は以下のコマンドで GPU を有効にして起動します：

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up
```

AMD ROCm環境の場合は、`.env` で `IRODORI_TTS_BACKEND=rocm` と設定し、ROCm 用の Compose ファイルを指定してビルド・再作成します：

```bash
docker compose -f compose.yaml -f compose.rocm.yaml up --build --force-recreate
```

以降は以下のコマンドで起動します：

```bash
docker compose -f compose.yaml -f compose.rocm.yaml up
```

CPU 専用の Docker イメージを作成する場合は、ビルド前に `.env` で `IRODORI_TTS_BACKEND=cpu` に設定してください。

ホストの `./voices` ディレクトリに配置された参照音声は、コンテナ内から利用できます。ダウンロードされた Hugging Face のモデルファイルは Docker ボリュームに保存されるため、コンテナを再作成しても再利用されます。

## クイックスタート

参照用の音声ファイルを `voices/` ディレクトリに配置します。ファイルはサーバー起動の前後どちらに配置しても構いません。リクエスト時に音声の解決が行われるタイミングでディレクトリがスキャンされます。

```text
voices/
  sample.wav
```

次に、音声合成（speech）エンドポイントを呼び出します：

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "こんにちは。これはIrodori-TTS of APIテストです。",
    "voice": "sample",
    "response_format": "wav"
  }' \
  --output speech.wav
```

OpenAI Python SDK を使用する場合のコード例：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8088/v1",
    api_key="not-used",
)

with client.audio.speech.with_streaming_response.create(
    model="irodori-tts",
    voice="sample",
    input="こんにちは。これはIrodori-TTSのAPIテストです。",
    response_format="wav",
) as response:
    response.stream_to_file("speech.wav")
```

SDK のメソッド名には `streaming_response` が含まれていますが、本サーバーは内部で全体の音声を生成してから返します。

## API 仕様

### `GET /health`

サーバーのステータスと現在の設定情報を返します。このエンドポイントはモデルをメモリにロードしません。

### `GET /v1/models`

音声合成エンドポイントで受け入れ可能なモデル ID を返します。

レスポンス例：

```json
{
  "object": "list",
  "data": [
    {
      "id": "irodori-tts",
      "object": "model",
      "created": 0,
      "owned_by": "irodori-tts"
    }
  ]
}
```

### `POST /v1/audio/speech`

音声を合成し、音声バイナリを返します。

リクエストパラメータ：

| パラメータ | 型 | 必須 | 備考 |
| --- | --- | --- | --- |
| `model` | string | はい | `IRODORI_MODEL_NAME` を変更していない限り `irodori-tts` を指定。 |
| `input` | string | はい | 合成対象のテキスト。 |
| `voice` | string / object | いいえ | 音声ID、または `{ "id": "voice_id" }`。省略した場合は `IRODORI_DEFAULT_VOICE` が使用されます。 |
| `response_format` | string | いいえ | `wav`、`mp3`、`flac`、`opus`、`aac`、または `pcm`。 |
| `speed` | number | いいえ | 話速（`0.25` から `4.0`）。値が大きいほど速くなります（内部でデュレーションスケールの逆数に変換されます）。 |
| `stream_format` | string | いいえ | チャンクごとの Server-Sent Events (SSE) 形式でのストリーミング出力を行う場合は `sse` を指定します。 |
| `irodori` | object | いいえ | Irodori 独自の実装オプション。 |

`stream_format: "sse"` を設定した場合、レスポンスの Content-Type は `text/event-stream` になります。
サーバーはテキストを自動チャンク分割して順次合成し、チャンクごとに `audio_chunk` イベントを発行して、最後に `done` イベントを返します。

チャンク間で声質の一貫性を保つため、`voice` または `irodori.ref_wav` で参照音声を指定することを強く推奨します。参照音声が指定されない場合、各チャンクは独立して合成されるため、チャンク間で声のトーンが変化する可能性があります。

```bash
curl -N http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "model": "irodori-tts",
    "input": "最初の文です。次の文です。",
    "voice": "sample",
    "response_format": "wav",
    "stream_format": "sse",
    "irodori": {
      "chunking_enabled": true,
      "chunk_min_chars": 1
    }
  }'
```

```text
event: audio_chunk
data: {"index":0,"text":"最初の文です。","format":"wav","media_type":"audio/wav","audio_base64":"...","seed":123,"total_to_decode":0.1}

event: audio_chunk
data: {"index":1,"text":"次の文です。","format":"wav","media_type":"audio/wav","audio_base64":"...","seed":123,"total_to_decode":0.1}

event: done
data: {"chunks":2}
```

各 `audio_base64` データには、そのチャンク単体の完全な音声ファイルデータが含まれているため、クライアント側は後続のチャンク生成を待ちながら、受信したチャンクから順次デコードして再生を開始することができます。

Irodori 独自オプション (`irodori` オブジェクトの構成)：

```json
{
  "model": "irodori-tts",
  "input": "こんにちは。",
  "voice": "sample",
  "response_format": "wav",
  "speed": 1.1,
  "irodori": {
    "num_steps": 24,
    "cfg_scale_text": 3.0,
    "cfg_scale_speaker": 5.0,
    "lora_adapter": "/models/adapters/speaker-a",
    "seed": 1234,
    "t_schedule_mode": "sway",
    "sway_coeff": -1.0
  }
}
```

主な `irodori` オプション：

| パラメータ | 備考 |
| --- | --- |
| `num_steps` | ディフュージョンのステップ数。値を大きくすると品質が向上する可能性がありますが、処理時間が長くなります。 |
| `seed` | 出力の再現性を保証するための固定乱数シード値。 |
| `cfg_scale_text` | テキストのガイダンス強度。 |
| `cfg_scale_speaker` | 話者（参照音声）のガイダンス強度。 |
| `lora_adapter` | このリクエストで動的にロードする PEFT LoRA アダプターディレクトリ。アダプターはベースモデルのチェックポイントにマージされずにキャッシュされます。 |
| `t_schedule_mode` | サンプリングのスケジュール（通常は `linear` または `sway`）。 |
| `sway_coeff` | `t_schedule_mode: "sway"` 使用時のスケジュール係数。 |
| `chunking_enabled` | このリクエストで自動的な長文テキストのチャンク分割を有効または無効にします。 |
| `chunk_min_chars` | チャンクの分割判定が行われる最小の（空白を除く）文字数。 |
| `first_sentence_chunk_min_chars` | 最初の文の分割時のみ適用される最小文字数（オプション）。 |

動的 LoRA ロードはランタイムプロセスごとに管理されます。特定のアダプターに対する最初のリクエストでメモリにロードされ、以降の同じアダプターへのリクエストはキャッシュから再利用されます。ロード後にベースモデルでの推論を行いたい場合は、`lora_adapter` を省略するか、`null`、`"none"`、`"base"` のいずれかに設定してください。また、動的 LoRA は `IRODORI_COMPILE_MODEL=true` とは併用できません。

### 音声管理 (Voice Management)

サーバーは `IRODORI_VOICES_DIR` から音声ファイルをスキャンします。拡張子を除いたファイル名がそのまま音声ID（voice ID）になります。

サポートされている音声拡張子：

- `.wav`
- `.flac`
- `.mp3`
- `.m4a`
- `.ogg`
- `.opus`
- `.aac`
- `.webm`

潜在特徴量（Latent reference）ファイルもサポートしています：

- `.pt`
- `.pth`

構成例：

```text
voices/
  alice.wav      -> voice: "alice"
  bob.flac       -> voice: "bob"
  cached.pt      -> voice: "cached"
```

また、`voices/voices.json` を作成して明示的にマッピングすることも可能です：

```json
{
  "alice": "alice.wav",
  "bob": "bob_reference.flac",
  "cached": "cached.pt"
}
```

`IRODORI_ALLOW_NO_REF_VOICE=true` の場合、`voice: "none"` を指定することで参照なしの合成も可能です。

音声ファイル管理用 API：

| メソッド | パス | 備考 |
| --- | --- | --- |
| `GET` | `/v1/audio/voices` | 登録済みの音声一覧を取得。 |
| `POST` | `/v1/audio/voices` | `multipart/form-data` 形式で `file` をアップロード（`voice_id` を任意指定可能）。 |
| `GET` | `/v1/audio/voices/{voice_id}` | アップロードされた音声ファイルのメタデータを取得。 |
| `PUT` | `/v1/audio/voices/{voice_id}` | 音声ファイルを置き換え。 |
| `DELETE` | `/v1/audio/voices/{voice_id}` | 音声ファイルを削除。 |

アップロード時の curl 実行例：

```bash
curl http://localhost:8088/v1/audio/voices \
  -F voice_id=sample \
  -F file=@sample.wav
```

## 長文テキストのチャンク分割

長文テキストのチャンク分割はデフォルトで有効になっています。

有効時、サーバーは以下の両方の条件を満たした箇所でテキストを分割します。

- 現在のチャンクの累積文字数が `chunk_min_chars`（空白除く）以上である
- 現在の文字が句読点（。、など）または改行である

`irodori.first_sentence_chunk_min_chars` を設定すると、最初の文のみ通常より小さな文字数しきい値で分割できます。2つ目以降の文は通常の `chunk_min_chars` に従います。

分割された各チャンクはシーケンシャルに合成された後、最終的に 1 つの音声ファイルに結合して返されます。

リクエストごとの個別上書き例：

```json
{
  "model": "irodori-tts",
  "input": "長い本文...",
  "voice": "sample",
  "response_format": "wav",
  "irodori": {
    "chunking_enabled": true,
    "chunk_min_chars": 80,
    "first_sentence_chunk_min_chars": 1
  }
}
```

なお、リクエストパラメータ `irodori.seconds` が指定されている場合は、固定の合成時間がリクエスト全体に適用されるため、チャンク分割はスキップされます。

## リクエストキュー

デフォルトでは、同時に処理される音声合成リクエストは 1 件のみです。追加のリクエストは処理枠が空くまで待機します。

待機挙動は以下の環境変数で調整可能です：

```env
IRODORI_MAX_CONCURRENT_SYNTHESIS=1
IRODORI_SYNTHESIS_WAIT_TIMEOUT=300
```

モデルのロードがタイムアウトした場合、あるいは指定された待機時間内に処理枠を確保できなかった場合、サーバーは HTTP 503 を返します。

## 設定パラメータ一覧

サーバーの設定は環境変数で行います。ローカル実行時や Docker Compose で使用する場合は、`.env.example` を `.env` にコピーして編集してください。

すべての環境変数は `IRODORI_` プレフィックスを持ちます。API リクエストで個別にパラメータが送信された場合は、そちらが環境変数より優先されます。

| 環境変数名 | デフォルト値 | 備考 |
| --- | --- | --- |
| `IRODORI_HOST` | `0.0.0.0` | サーバーのホスト名。 |
| `IRODORI_PORT` | `8088` | サーバーのポート番号。 |
| `IRODORI_TTS_BACKEND` | `cu128` | Docker ビルド時のバックエンド：`cu128`, `rocm`, `cpu`。 |
| `IRODORI_API_KEY` | 未設定 | 任意の Bearer 認証トークン。 |
| `IRODORI_MODEL_NAME` | `irodori-tts` | リクエストで使用するモデル ID。 |
| `IRODORI_HF_CHECKPOINT` | `Aratako/Irodori-TTS-500M-v3` | `model.safetensors` を含む Hugging Face リポジトリ。 |
| `IRODORI_CHECKPOINT` | 未設定 | ローカルのチェックポイントパス。指定時は `IRODORI_HF_CHECKPOINT` より優先。 |
| `IRODORI_CODEC_REPO` | `Aratako/Semantic-DACVAE-Japanese-32dim` | DACVAE コーデックのリポジトリまたはローカルパス。 |
| `IRODORI_MODEL_DEVICE` | `auto` | `auto`, `cuda`, `mps`, `cpu` から選択。 |
| `IRODORI_CODEC_DEVICE` | `auto` | `auto`, `cuda`, `mps`, `cpu` から選択。 |
| `IRODORI_MODEL_PRECISION` | `fp32` | `fp32` または `bf16`。 |
| `IRODORI_CODEC_PRECISION` | `fp32` | `fp32` または `bf16`。 |
| `IRODORI_COMPILE_MODEL` | `false` | 推論コアメソッドの `torch.compile` 有効化。動的 LoRA を使用する場合は無効にしてください。 |
| `IRODORI_COMPILE_DYNAMIC` | `false` | `torch.compile` で `dynamic=True` を指定。 |
| `IRODORI_PRELOAD` | `false` | サーバー起動時にモデルをロード。 |
| `IRODORI_MODEL_LOAD_TIMEOUT` | `300` | モデルロードの待機タイムアウト秒数。 |
| `IRODORI_MAX_CONCURRENT_SYNTHESIS` | `1` | 同時合成実行の最大スロット数。 |
| `IRODORI_SYNTHESIS_WAIT_TIMEOUT` | `300` | 合成スロット取得の待機タイムアウト秒数。 |
| `IRODORI_VOICES_DIR` | `voices` | 参照音声ファイルが配置されるディレクトリ。 |
| `IRODORI_DEFAULT_VOICE` | 未設定 | リクエスト時に `voice` が省略された場合のデフォルト音声 ID。 |
| `IRODORI_ALLOW_NO_REF_VOICE` | `true` | `voice: "none"` による参照なし合成の許可。 |
| `IRODORI_DEFAULT_RESPONSE_FORMAT` | `wav` | デフォルトの音声出力形式。 |
| `IRODORI_DEFAULT_NUM_STEPS` | `40` | デフォルトのディフュージョンステップ数。 |
| `IRODORI_DEFAULT_T_SCHEDULE_MODE` | `linear` | デフォルトのタイムステップスケジュール。 |
| `IRODORI_DEFAULT_SWAY_COEFF` | `-1.0` | `sway` スケジュール選択時のデフォルト係数。 |
| `IRODORI_DEFAULT_DURATION_SCALE` | `1.0` | デフォルトの話速倍率。 |
| `IRODORI_DEFAULT_CFG_SCALE_TEXT` | `3.0` | デフォルトのテキスト CFG スケール。 |
| `IRODORI_DEFAULT_CFG_SCALE_SPEAKER` | `5.0` | デフォルトの話者 CFG スケール。 |
| `IRODORI_DEFAULT_CFG_GUIDANCE_MODE` | `independent` | デフォルトの CFG ガイダンスモード。 |
| `IRODORI_DEFAULT_CHUNKING_ENABLED` | `true` | デフォルトで句読点による自動チャンク分割を有効にする。 |
| `IRODORI_DEFAULT_CHUNK_MIN_CHARS` | `80` | チャンク分割判定を行う最小文字数。 |
| `IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS` | 未設定 | 最初の文のみに適用する最小チャンク文字数。 |

## 開発者向け

テストの実行：

```bash
uv run --extra dev pytest
```

コードの静的解析（Linter）：

```bash
uv run --extra dev ruff check src tests
```

バイトコードコンパイルの確認：

```bash
uv run python -m compileall src tests
```

## ライセンス

このサーバーコードは MIT ライセンスの下でリリースされています。詳細は [LICENSE](LICENSE) をご覧ください。

モデルの重みおよびコーデックアセットは個別に配布されています。それぞれのライセンスおよび使用条件については、各 Hugging Face モデルカードをご参照ください。

- [Aratako/Irodori-TTS-500M-v3](https://huggingface.co/Aratako/Irodori-TTS-500M-v3)
- [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
