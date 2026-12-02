# Centered Active Readout Attribution for Decider Flash v1.3

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yosshstd/decision-attribution/blob/main/notebooks/decision_attribution_colab.ipynb)

公開リポジトリ: <https://github.com/yosshstd/decision-attribution>

No license is granted for this repository. Third-party model, serving, and
example-image terms are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

`perplexity-ai/pplx-decider-flash-v1.3` の判断マーカー
`<|fim_suffix|>` について、判断ベクトルへ寄与した入力トークンを
**Forward 1 回 + VJP 1 回**で算出します。

Version `11.1.0` の既定バックエンドは
`fxoz/pplx-decider-flash-v1.3-GGUF` の Q4_K_M です。推論経路は
llama-tq の C++ 実装で、PyTorch と Transformers を import しません。
画像入力では、同じリポジトリのF16 Vision Projectorをmtmd経由で読み込みます。

## 手法

現在の質問で有効な Decider Readout 行だけを選びます。

```text
z = W_active h_marker
z_tilde = z - mean(z)
L = 1/2 ||z_tilde||^2
```

入力トークンの Embedding を `e_i`、損失の Gradient を `g_i` として、
次の値をトークン重要度にします。

```text
g_i = ∂L / ∂e_i
R_i = ||g_i ⊙ e_i||_2
```

- Noul・Choice・Score で同じ計算
- 特定の Choice を支持する寄与度ではない
- 全 255 Readout 行ではなく、現在の質問で有効な行だけを使用
- テキストトークンと画像パッチを同じ入力系列として分析
- 乱数投影なし
- 追加学習なし
- Backward は入力 Embedding への 1 VJP
- 出力は入力トークンごとの非負スカラー

## Q4_K_M と Decider Readout

対象 GGUF は 4.84B パラメータ、語彙数 248,320 です。Decider の
255 行 Readout は、`decision_config.json` の `token_ids` が指す
語彙行へ展開され、残りの行はゼロです。実装はその対応を使い、
質問の Choice 数に相当する行だけを `GGML_OP_GET_ROWS` で選択して
から Matrix Multiplication と損失を構築します。

Q4_K / Q6_K のモデル重みは凍結したままです。通常の Token-ID 経路で
Embedding を計算し、数値ゼロの F32 加算 Leaf を入力に加えます。Forward
値は変わらず、この Leaf への Gradient は入力 Embedding への Gradient と
等しいため、1 回の VJP で全トークンの勾配を取得できます。

248,320 行の Output Matrix は CPU に保持します。Forward では現在の
質問に必要な Decider 行だけを F32 Graph Input として GPU に送るため、
非選択行の計算と GPU VRAM 消費を避けます。

## Decider Protocol

GGUF 内の chat template を推測せず、公式 Protocol v4 を実装しています。

```text
system prompt
State
<|fim_middle|>
Question
Options
<|fim_suffix|>
```

入力をトークン化し、マーカー位置、Readout 行、トークン文字列、
文字 Offsets、State / Question / Choice / Special の Segment を
保持します。公式 Encoder との全 Input ID 一致をテストしています。

## 対象モデル

```text
repo:   fxoz/pplx-decider-flash-v1.3-GGUF
file:   pplx-decider-flash-v1.3-Q4_K_M.gguf
bytes:  3,816,314,208
sha256: be71648b53548959a995f5a4404264d9edefeab775ff51d3b6a14b3b882c7600

vision: mmproj-pplx-decider-flash-v1.3-F16.gguf
bytes:  672,423,424
sha256: 2766d3f191527be5450d3c621121e53f7abc86597812ee08e12881f880167393
```

Vision Projectorが未配置でもテキスト推論は動作します。画像推論だけが無効になります。

## 必要環境

- Python 3.12 以上
- `uv`
- C++17 Compiler
- CMake
- CPU 推論可
- GPU 推論は CUDA 対応 llama-tq と NVIDIA GPU

Python仮想環境はプロジェクト直下の`.venv`です。既定ではGGUF推論に必要な
依存だけを導入し、PyTorch系の旧NF4経路は任意extraに分離しています。

```bash
git clone https://github.com/yosshstd/decision-attribution.git
cd decision-attribution
uv sync
```

旧NF4経路も使う場合だけ:

```bash
uv sync --extra legacy-nf4
```

Google Colabでは[Notebook](notebooks/decision_attribution_colab.ipynb)を開き、
上から順に実行してください。初回はモデル・Projector約4.5GBの取得とCUDAビルドを
含めて約5〜15分かかります。

Q4_K_M GGUF 本体に加え、公式 Decider の Tokenizer と
`decision_config.json` が必要です。小さい二つの Asset は次で取得できます。

```bash
scripts/fetch_decider_assets.sh
```

取得先とSHA-256は[assets/manifest.json](assets/manifest.json)に固定しています。
既定のキャッシュは`~/.cache/decision-attribution/`です。

Vision Projectorも取得する場合:

```bash
scripts/fetch_decider_assets.sh --with-mmproj
```

モデル本体を含む全資産を取得する場合:

```bash
uv run python scripts/fetch_assets.py --component all
```

CLIとUIのパスは`DECISION_ATTRIBUTION_HOME`でまとめて変更できます。個別上書き用の
`DECIDER_GGUF`、`DECIDER_MMPROJ`、`DECIDER_TOKENIZER`、
`DECIDER_DECISION_CONFIG`、`LLAMA_ATTRIBUTION_BIN`も利用できます。

## Native Runtime のビルド

Native Runtime は llama-tq `f572e7348edafba2df338a50e3fd8403b8855d4b`
に、このプロジェクト用の Attribution API と `llama-attribution` を追加した
ものです。ビルド方法と再現用 Patch は [native/README.md](native/README.md)
にあります。

```bash
scripts/build_native.sh cpu
scripts/build_native.sh cuda
```

既定の実行ファイル:

```text
$DECISION_ATTRIBUTION_HOME/llama-tq/build-cuda-attribution/bin/llama-attribution
```

## CLI

状態確認:

```bash
uv run decision-attribution status
```

Noul:

```bash
uv run decision-attribution explain \
  --state "山田さんは本番DBを削除した。" \
  --instructions "これは重大な事故ですか？" \
  --top-k 12 \
  --output outputs/noul.json
```

画像付きNoul:

```bash
uv run decision-attribution explain \
  --state "画像の上半分と下半分の色を判断してください。" \
  --instructions "上半分は緑ですか？" \
  --image path/to/image.png
```

`--image`は複数回指定できます。画像は公式ProtocolどおりStateより前に置かれ、
Vision Projectorの出力がテキストEmbeddingと同じVJPへ入ります。
8GB GPUでは画像トークン上限の既定値を256にしています。必要なら
`--image-max-tokens`で変更できます。

Choiceは説明文を`--option`で列挙できます。A/B/Cは自動採番されます。

```bash
uv run decision-attribution explain \
  --state "..." \
  --instructions "この事象は何に該当しますか？" \
  --option "正常な業務操作" \
  --option "不正なデータ操作" \
  --option "ハードウェア障害"
```

詳細なScore指定や既存クライアントとの互換性が必要な場合は
`--question-json`も利用できます。

CPU で実行する場合:

```bash
uv run decision-attribution explain \
  --cpu \
  --native-binary "$DECISION_ATTRIBUTION_HOME/llama-tq/build-attribution/bin/llama-attribution" \
  --state "..." \
  --instructions "..."
```

既存の NF4 PyTorch 経路も比較用に残しています。

```bash
uv run decision-attribution explain --backend nf4 ...
```

## UI

```bash
uv run decision-attribution-ui
```

既定では Q4_K_M CUDA Runtime を初回推論時に起動します。
UI は次の表示と操作を提供します。

- Noul / Choice / Score
- 選択肢は1行に1項目を入力し、A/B/Cを自動採番
- 空欄除外と選択肢の重複検証
- 複数画像のアップロード、サムネイル、サンプル入力
- 判断・画像根拠・テキスト根拠・JSONのタブ表示
- 確率バーと最も有力な選択肢の強調
- 選択された有効 Readout 行と温度付き確率
- State のみ / 全 Token
- Special Token の表示切り替え
- 白から濃赤への単色ヒートマップ
- 画像パッチ重要度を元画像へ重ねた赤色オーバーレイ
- 画像パッチ重要度の画像単位集約
- Segment 集計
- JSON 保存

CPU UI:

```bash
uv run decision-attribution-ui \
  --cpu \
  --native-binary "$DECISION_ATTRIBUTION_HOME/llama-tq/build-attribution/bin/llama-attribution"
```

## Native API

追加した公開 API:

```c
int32_t llama_attribution_eval(
    struct llama_context * ctx,
    const llama_token * tokens,
    int32_t n_tokens,
    int32_t attribution_marker,
    const llama_token * readout_rows,
    int32_t n_readout_rows,
    float * logits_out,
    float * importance_out,
    float * loss_out);

int32_t llama_attribution_eval_media(
    struct llama_context * ctx,
    const llama_token * tokens,
    int32_t n_tokens,
    const llama_pos * positions,
    int32_t n_pos_per_token,
    const int32_t * image_starts,
    const int32_t * image_token_counts,
    int32_t n_images,
    const float * image_embeddings,
    int64_t n_image_embeddings,
    int32_t attribution_marker,
    const llama_token * readout_rows,
    int32_t n_readout_rows,
    float * logits_out,
    float * importance_out,
    float * loss_out);
```

内部では次を同じ Graph に含めます。

1. Token Embedding を F32 Activation として入力
2. 事前に計算した有効 Readout 行を選択
3. Marker Hidden State との積
4. Mean Centering と Squared L2 Energy
5. `ggml_build_backward_expand()`
6. Embedding Gradient と元 Embedding の積の L2 Norm

画像ありではmtmdがVision Encoderを実行し、画像パッチEmbeddingをF32入力へ
コピーします。テキストはGGUF Embedding表からF32へ展開します。画像のM-RoPE位置は
mtmdの相対位置から構成し、系列全体を1 UBatchで処理します。

## 検証済み

- 公式 Protocol Encoder と 79 Token の全 ID が一致
- 公式 Validation の 104 Token Choice Request と全 ID が一致
- 公式画像Validationと同じ144 Token列、画像境界40/41-104/105に一致
- CPU Q4_K_M の Forward + VJP が完走
- 3 択 Validation の確率が公式 Q4 参照値と一致
- CPU Forward + VJP は約 24 秒
- PyTorch / Transformers を GGUF 推論で import しない
- Python Tests: `17 passed`、`2 optional legacy modules skipped`

### GPU 実測

RTX 3060 Ti 8GB、Q4_K_M、Short Japanese Prompt、CUDA 12.4:

| Question | Tokens | Readout rows | Latency | VRAM delta |
|---|---:|---:|---:|---:|
| Noul (first query) | 79 | 2 | 455 ms | 2913 MiB |
| Noul (warm query) | 79 | 2 | 301 ms | 2908 MiB |
| Choice (3) | 99 | 3 | 339 ms | 3045 MiB |
| Score (4) | 92 | 4 | 327 ms | 2999 MiB |
| Image Choice top (144) | 144 | 3 | 691 ms | 3963 MiB |
| Image Choice bottom (144) | 144 | 3 | 646 ms | 3986 MiB |
| General red bus (image 252) | 344 | 3 | 1185 ms | 5343 MiB |

純粋な Native Forward + VJP は約 `440 ms` でした。Python Tokenization と
JSON 変換を含む UI 経路でも Warm 約 `300 ms` です。

Noul の実行例:

```text
State:   山田さんは本番DBを削除した。
Question: これは重大な事故ですか？
Logits:   9.542104, 15.473909
P(true):  0.988559
```

State 内の上位トークンは `番`、`本`、`さんは`、`削除`、`DB` でした。
完全な結果は
[examples/gguf-gpu-noul.json](examples/gguf-gpu-noul.json) にあります。

公式Validation画像の結果:

| Question | Choice | Probability | Official reference |
|---|---|---:|---:|
| TOP half color | green | 0.998613 | 0.998780 |
| BOTTOM half color | blue | 0.999024 | 0.999017 |

画像例は
[examples/gguf-gpu-image-choice-top.json](examples/gguf-gpu-image-choice-top.json)
と[examples/gguf-gpu-image-choice-bottom.json](examples/gguf-gpu-image-choice-bottom.json)
にあります。入力画像は[examples/decider-image-validation.png](examples/decider-image-validation.png)です。

### ネット公開写真での確認

Wikimedia Commonsの“Tower Bridge 001.jpeg”（Geraldshields11、CC BY-SA 4.0）を
画像生成なしで取得して実行しました。

| Question | Expected | Answer | Probability |
|---|---|---|---:|
| 中心的な建造物 | bridge | bridge | 0.995771 |
| 赤いバスの有無 | true | true | 0.823454 |
| 曇り空 | true | true | 0.996691 |

赤いバスの質問では、橋の下部に写る小さなバス付近が最も強く表示されました。
比較レポートは[examples/web-tower-bridge-report.html](examples/web-tower-bridge-report.html)、
出典情報は[examples/web-tower-bridge-source.json](examples/web-tower-bridge-source.json)です。

## 制約

- 標準 llama.cpp ではなく Patch 済み llama-tq が必要
- 非 Causal Full Attention の全 Sequence が 1 UBatch に収まる必要がある
- 既定の最大入力長は 2,048 Token
- 画像入力にはF16 Vision Projectorが必要
- 画像入力はローカルファイルパスを使用する
- 8GB GPUのBackwardを考慮し、既定の画像トークン上限は256
- 画像トークンを768以上にすると8GB GPUではOOMになり得る
- 1 API 呼び出しで 1 Question を分析
- Readout Energy Norm の局所 Gradient であり、因果効果を保証しない
- 3 択以上では Vector Norm を変えず方向だけ変える影響を見逃し得る
- CPU の Q4_K VJP は遅い
- Runtime は測定時点の VRAM 増分を `nvidia-smi` から取得し、
  真の VRAM High Watermark ではない

## テスト

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```
