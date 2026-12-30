# Krea2 Trainer

Krea2 Trainer 是從 [`kohya-ss/musubi-tuner`](https://github.com/kohya-ss/musubi-tuner) 抽離出來的 **Krea 2 專用 LoRA 訓練器**。

這不是把 `krea2_train_network.py` 硬改成單檔訓練器，而是保留 musubi-tuner 裡 Krea2 需要的共用訓練骨架，裁掉其他模型架構的公開入口，整理成可獨立安裝與執行的 package。

目標是做成一個乾淨的 **Krea2-only pruned standalone trainer**：

- 專注 Krea 2 LoRA training。
- 保留原 musubi-tuner 的 shared trainer / dataset / network 邏輯。
- 支援 latent cache、text encoder cache、RAW DiT LoRA training、Turbo sampling。
- 支援 Advanced Optimizers。
- 不支援非 Krea2 架構，不把訓練邏輯重寫成另一套。

---

## 快速導覽

- **初次使用**：[安裝](#安裝) → [模型檔](#需要準備的模型檔) → [資料集設定](#資料集設定) → [標準訓練流程](#標準訓練流程)。
- **第一階段品質分流**：[TQD 配置與範例](#timestep-aware-quality-decoupling-tqd選用)。
- **既有 LoRA 的第二階段訓練**：先讀下方模式說明，再看 [RFT／FlowDPO 指南](docs/post-training.md) 或 [FlowCPO 指南](docs/flow-cpo.md)。
- **環境與追蹤**：[W&B logging](#wb-logging)、[容器訓練](#容器訓練)、[疑難排解](#疑難排解)。
- **驗證範圍**：[RFT／FlowDPO 驗證](docs/post-training-verification.md)、[FlowCPO 驗證](docs/flow-cpo-verification.md)。
- **計算優化**：[CPO／TQD 優化項目、相容性與數值驗證](docs/training-compute-optimizations.md)。
- **新 LoRA／TQD 加速**：[throughput 模式、完整 RAW 模型短測與使用方法](docs/fresh-training-throughput.md)。
- [GB10 原生 FP8 操作方式、效能與梯度對照](docs/gb10-native-fp8.md) · [移植後的 musubi-tuner 更新](docs/krea2-upstream-review.md)
- **吞吐量測與第一輪改善**：[step cap、DPO 去重、profiler 與小型 GPU A/B](docs/training-throughput-round1.md)。

## 訓練模式

所有模式共用 `krea2-train-lora`，不需要另外安裝 FlowCPO package。

- **標準 LoRA／TQD**：不指定 `--post_training`。先學習概念、風格或人物；TQD 是可選的資料品質／timestep 路由。
- **RFT**：`--post_training rft`。只對 chosen 圖片做 flow-matching 訓練，依 `(chosen, prompt)` 去重。
- **FlowDPO**：`--post_training flow_dpo`。使用 chosen/rejected 配對，對照固定的底模＋第一階段 LoRA，學習偏好差異。
- **FlowCPO**：`--post_training flow_cpo`。使用相同配對，以第二階段 LoRA 的 FP32 EMA 作 old policy，進行正向／鏡像 velocity 回歸。

### 第二階段共同契約

1. 先完成 latent／text cache，並建立原始圖片 basename 的偏好 JSONL；詳細格式見 [資料契約](docs/post-training.md)。DPO／CPO 每一對須有相同 prompt、conditioning、latent shape 與 bucket；只設定 `resolution = [1024, 1024]` 不會把既有 cache 強制改成正方形。
2. 用 `--reference_lora` 指定要保留的第一階段 LoRA。第二階段新增獨立增量 adapter，不覆蓋或訓練第一階段。
3. 明確指定 `--mixed_precision bf16` 或 `fp16`；DPO／CPO 使用 `--timestep_sampling uniform --weighting_scheme none`。不要套用 `--preset` 或 TQD 配方。
4. 使用不同的 `--output_dir`／`--output_name` 區隔實驗。輸出只有第二階段增量 LoRA，推論仍需同一底模＋第一階段 LoRA。
5. 要續訓就加 `--save_state`，並用 `--resume` 指向同一方法的相容 state 目錄；不能把 DPO state 當 CPO state 載入，也不能用 `--network_weights` 代替完整續訓。

### FlowCPO 啟動範本

以下使用由你替換的路徑；本機已核對的命令見 [FlowCPO 指南](docs/flow-cpo.md#從原訓練目錄執行)。先沿用已驗證的第一階段，不預設 CPO 一定比 DPO 更快或畫質更好。

```bash
krea2-train-lora \
  --post_training flow_cpo \
  --dataset_config /path/to/dataset.toml \
  --preference_manifest /path/to/pairs.jsonl \
  --preference_batch_size 1 \
  --dit /path/to/krea2_raw_bf16.safetensors \
  --reference_lora /path/to/stage1.safetensors \
  --network_module krea2_trainer.networks.lora_krea2 \
  --network_dim 32 --network_alpha 16 \
  --flow_cpo_beta 0.5 --flow_cpo_lambda 1 --flow_cpo_ema_decay 0.99 \
  --timestep_sampling uniform --weighting_scheme none \
  --mixed_precision bf16 --sdpa --gradient_checkpointing \
  --optimizer_type AdamW --optimizer_args weight_decay=0.01 \
  --learning_rate 1e-5 --max_train_steps 500 --seed 17415 \
  --save_state --save_every_n_steps 100 \
  --output_dir /path/to/output/flow_cpo --output_name stage2_flow_cpo
```

- **CPO beta 不是 DPO beta**：不要保留 `--flow_dpo_beta 100`；上面的 `0.5 / 1 / 0.99` 是試驗起點，不是已驗證最佳值。
- **Optimizer 限制**：CPO 目前只允許 AdamW、Adam、SGD、AdamW8bit 及列出的 `torch.optim` 等價名稱。CPU 整合測試使用 AdamW；AdamW8bit GPU 未驗證。**不要沿用 `Adopt_adv` 或其專屬 optimizer args。**
- **記憶體與效能**：保留 gradient checkpointing；不支援 compile、block swap、checkpoint CPU offload、full reduced-precision policy 或非零 `scale_weight_norms`。
- **保存與續訓**：CPO state 額外包含 `krea2_flow_cpo_ema.safetensors` 與 `krea2_post_training_state.json`。只載入 native LoRA 不會恢復 optimizer／EMA；EMA sidecar 也不是一般推論 LoRA。
- **W&B**：需要追蹤時加 `--log_with wandb --log_config --log_tracker_name krea2-trainer --wandb_run_name stage2_flow_cpo`；只指定 run name 不等於啟用 tracker。

下方標準訓練的 preset、TE refresh、Turbo sampling 與 Advanced Optimizers 範例，**不代表可直接套用到離線後訓練**。完整限制以各方法指南與 CLI validation 為準。

## 專案狀態

目前版本：`0.2.0`

這份 trainer 適合第一版 standalone 工作流：

1. 建立資料集設定檔 `dataset.toml`
2. 快取 Qwen-Image VAE latents
3. 快取 Qwen3-VL text encoder outputs
4. 使用 Krea2 RAW DiT 訓練 LoRA
5. 可選擇在 sample 階段使用 Krea2 Turbo DiT 產圖

---

## 目錄結構

```text
krea2-trainer/
  pyproject.toml
  README.md
  ATTRIBUTION.md

  src/krea2_trainer/
    scripts/
      train_lora.py
      cache_latents.py
      cache_text_encoder.py

    krea2/
      krea2_mmdit.py
      krea2_encoder.py
      krea2_sampling.py
      krea2_utils.py

    qwen_image/
      qwen_image_autoencoder_kl.py
      qwen_image_utils.py
      qwen_image_model.py
      qwen_image_modules.py

    krea2_post_training.py
    krea2_flow_cpo.py

    training/
      preference.py
      flow_cpo.py
      trainer_base.py
      parser_common.py
      accelerator_setup.py
      sampling_prompts.py
      timesteps.py

    dataset/
      preference_dataset.py
      architectures.py
      bucket.py
      cache_io.py
      config_utils.py
      datasources.py
      image_video_dataset.py
      media_utils.py

    networks/
      lora.py
      lora_krea2.py
      loha.py
      lokr.py
      network_arch.py

    modules/
      attention.py
      custom_offloading_utils.py
      fp8_optimization_utils.py
      fp8_scaled_mm.py
      lr_schedulers.py
      scheduling_flow_match_discrete.py

    utils/
      model_utils.py
      train_utils.py
      safetensors_utils.py
      lora_utils.py
      sai_model_spec.py
      huggingface_utils.py
      image_utils.py
      device_utils.py
```

`hunyuan_model/` 目前保留一小部分 compatibility subset，主要是因為 upstream shared cache helper 在 module import 階段仍會引用它。公開 CLI 仍然只針對 Krea2。

---

## 安裝

建議使用 Python 3.10～3.12。

### 使用 uv 安裝

CUDA 版本擇一安裝。

```bash
cd ~/Workspace/krea2-trainer
uv sync --extra cu128
```

或 CUDA 12.4：

```bash
uv sync --extra cu124
```

或 CUDA 13.0：

```bash
uv sync --extra cu130
```

### 使用 pip editable 安裝

```bash
cd ~/Workspace/krea2-trainer
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

如果要手動安裝 PyTorch，請依照你的 CUDA 環境安裝對應 wheel。

---

## 依賴

主要依賴包含：

- `torch`
- `torchvision`
- `accelerate==1.6.0`
- `bitsandbytes`
- `diffusers==0.32.1`
- `transformers==4.57.6`
- `safetensors==0.4.5`
- `adv_optm>=2.5.12`

---

## CLI 指令

安裝後會提供四個 console scripts：

```bash
krea2-cache-latents
krea2-cache-text
krea2-train-lora
krea2-download-models
```

也可以用 module 方式執行：

```bash
python -m krea2_trainer.scripts.cache_latents
python -m krea2_trainer.scripts.cache_text_encoder
python -m krea2_trainer.scripts.train_lora
```

訓練時通常搭配 `accelerate launch`：

```bash
accelerate launch -m krea2_trainer.scripts.train_lora ...
```

---

## 需要準備的模型檔

### 1. Krea2 RAW DiT

用於 LoRA 訓練。

參數：

```bash
--dit models/krea2/raw.safetensors
```

standalone 版也提供 alias：

```bash
--raw_dit models/krea2/raw.safetensors
```

`--raw_dit` 等同於 `--dit`。

### 2. Qwen-Image VAE

Krea2 使用 Qwen-Image VAE 做 latent encode/decode。

參數：

```bash
--vae models/qwen_image_vae.safetensors
```

### 3. Qwen3-VL text encoder

用於快取 Krea2 需要的 text hidden-state stack。

參數：

```bash
--text_encoder models/qwen3_vl_4b.safetensors
```

### 4. Krea2 Turbo DiT（選用）

推薦 workflow 是：

- RAW DiT：訓練 LoRA
- Turbo DiT：訓練中 sample / inference

參數：

```bash
--turbo_dit models/krea2/turbo.safetensors
```

可以加上：

```bash
--turbo_dit_cache
```

這會把 Turbo weights 留在 CPU RAM 中，sample 時比較快，但會增加 CPU 記憶體使用量。

---

## 資料集設定

Krea2 Trainer 沿用 musubi-tuner 的 TOML dataset config 流程。

基本概念：

- 圖片資料集由 `dataset.toml` 指定。
- 圖片 caption 可以來自 caption 檔或資料集設定。
- latent cache 與 text encoder cache 會依照 dataset config 產生對應 cache 檔。
- Krea2 是 image-only 工作流，不支援 video dataset。

簡化範例：

```toml
[general]
resolution = [1024, 1024]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = false

[[datasets]]
image_directory = "/path/to/images"
cache_directory = "/path/to/cache"
```

實際可用欄位仍以 upstream musubi-tuner dataset parser 支援的格式為準。

### Timestep-aware Quality Decoupling (TQD)（選用）

TQD 用來處理訓練資料品質不均的情況，依照不同品質面向（結構 vs. 細節），把樣本分配到較適合學習的噪聲階段。Krea2 是 image-only trainer，因此將影片 TQD 的 Motion/Visual Quality 對應為：

- `structure_score`：全局主體、姿勢、構圖與空間關係是否可靠。
- `detail_score`：臉部、材質、服裝配件、局部紋理與清晰度是否可靠。

兩個分數都必須在 `[0, 1]` 之間，並以 JSONL manifest 提供給單一 dataset。建議先用 1–5 分人工評分，再用 `(rating - 1) / 4` 正規化；例如 5 分為 `1.0`、3 分為 `0.5`、1 分為 `0.0`。

#### 操作範例

你可以直接針對原始圖片產生分數範本（不需等待 latent cache 完成）：

```bash
export IMAGE_DIR=/path/to/images
export SCORE_FILE=/path/to/rosie_tqd_scores.jsonl

python - <<'PY' > "$SCORE_FILE"
import json
import os
from pathlib import Path

image_dir = Path(os.environ["IMAGE_DIR"])
# 支援常見圖片副檔名
for image_file in sorted(image_dir.iterdir()):
    if image_file.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]:
        print(json.dumps({
            "image_file": image_file.name,
            "structure_score": 0.5,
            "detail_score": 0.5,
        }))
PY
```

逐筆檢查並修改 `rosie_tqd_scores.jsonl`。`image_file` 必須是來源圖片的檔名，不能寫絕對路徑；每張訓練圖片都必須剛好有一筆分數：

```json
{"image_file":"rosie_0001.png","structure_score":0.91,"detail_score":0.84}
{"image_file":"rosie_0002.webp","structure_score":0.88,"detail_score":0.42}
```

> **注意：** 舊版的 `cache_file` 鍵值（例如 `{"cache_file": "rosie_0001_1024x1536_krea2.safetensors", ...}`）仍保留向下相容性，但建議新專案全面改用 `image_file`。

在對應的 dataset 設定加入 manifest：

```toml
[[datasets]]
image_directory = "/path/to/images"
cache_directory = "/path/to/cache"
tqd_score_file = "/path/to/rosie_tqd_scores.jsonl"
```

使用 TQD 訓練時，不要加 `--preset lora-default`：目前該 preset 會把 `--timestep_sampling` 重設為 `shift`。請明確展開 LoRA 設定，並將 timestep sampler 設為 `tqd_krea2_shift`：

```bash
accelerate launch --num_cpu_threads_per_process 1 \
  -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --sdpa \
  --mixed_precision bf16 \
  --weighting_scheme none \
  --optimizer_type adamw8bit \
  --learning_rate 1e-4 \
  --gradient_checkpointing \
  --network_module krea2_trainer.networks.lora_krea2 \
  --network_dim 32 \
  --network_alpha 32 \
  --timestep_sampling tqd_krea2_shift \
  --tqd_kappa_base 2 \
  --tqd_kappa_max 8 \
  --tqd_quality_weighting \
  --max_train_epochs 16 \
  --save_every_n_epochs 1 \
  --output_dir output \
  --output_name my_krea2_tqd_lora
```

#### `--tqd*` 參數

| 參數 | 型別／預設值 | 說明 |
| --- | --- | --- |
| `--tqd_kappa_base FLOAT` | `float`／`2.0` | TQD Beta 分布的基礎 concentration。只有 `--timestep_sampling tqd_krea2_shift` 會使用。必須大於 `0`；當 structure 與 detail 分數相同且設為 `2.0` 時，CDF sampling 為 uniform，會還原 Krea2 原生的 pre-shift logit-normal 分布。提高此值會讓 timestep 更集中，降低則會讓分布更分散。 |
| `--tqd_kappa_max FLOAT` | `float`／`8.0` | structure/detail 差距最大時使用的 Beta concentration 上限；實際 concentration 會依 `abs(structure_score - detail_score)` 在 `tqd_kappa_base` 與此值之間線性插值。必須大於或等於 `--tqd_kappa_base`。提高此值會讓品質面向明顯失衡的樣本更集中在對應的高噪聲或低噪聲區域。 |
| `--tqd_max_skew FLOAT` | `float`／`0.5`（launcher 預設 `0.42`） | 控制 Beta 平均數 $\mu = 0.5 + \text{skew}\cdot(s - d)$ 偏離 `0.5` 的上限（範圍 `(0, 0.5]`）。設為 `0.42` 可避免極端失衡樣本（如 `1.0 / 0.0`）退化到幾乎純白噪音（$t \to 1$）或零噪音端點，同時保留等分樣本的原分布。 |
| `--tqd_quality_weighting` | flag／預設關閉 | 啟用每筆樣本的 mean-one TQD 品質加權，不會改變 batch 大小、epoch step 數或抽樣次數。 |
| `--tqd_quality_mode {max,mean,timestep}` | `str`／`max`（launcher 預設 `timestep`） | 品質計算模式：`max` 為 $\max(s, d)$；`mean` 為 $(s+d)/2$；`timestep` 為 $u\cdot s + (1-u)\cdot d$，與實際抽到的噪聲分位數 $u$ 動態耦合（高噪聲重結構、低噪聲重細節，避免失衡樣本抽偏時污染弱項）。 |
| `--tqd_quality_norm {auto,global,batch}` | `str`／`auto` | `global` 與 `auto` 依資料集的重複次數和抽樣分布計算期望品質，目標平均權重為 1。**`batch_size=1` 也能加權**。`batch` 僅以單一 microbatch 平均正規化，單筆非零樣本的權重恆為 1。 |
| `--tqd_quality_power FLOAT` | `float`／`1.0` | 品質分數指數 $\gamma > 0$（大於 `1.0` 會進一步拉開高品質與低品質樣本的權重差距）。 |
| `--merge_dataset_buckets` | flag／預設關閉 | 合併多個 `[[datasets]]` 的長寬比 buckets（亦可在 `dataset.toml` 的 `[general]` 設定 `merge_buckets = true`），避免多子資料集在 `batch_size > 1` 時產生大量殘缺小 batch。 |
| `--loss_type {mse,charbonnier,huber}` | `str`／`mse` | Flow-matching 速度場誤差函數；混合噪點或品質不均資料集可改用 `charbonnier`（pseudo-Huber）或 `huber`（搭配 `--loss_huber_delta`）降低離群值梯度衝擊。 |
| `--gradient_checkpointing_interval INT` | `int`／`1` | 啟用 `--gradient_checkpointing` 後從第 0 層開始，每 N 層做一次 checkpoint。間隔越大，反向重算越少，保留的 activation 越多。H2D-only 串流區塊一律重算，避免權重緩衝區被覆寫。詳見 [GB10 實測](docs/gb10-native-fp8.md)。 |
| `--gradient_checkpointing_cpu_offload` | flag／預設關閉 | 搭配 `--gradient_checkpointing`，將 checkpoint 保存的輸入暫存到 CPU。這會增加傳輸量，適合 GPU 記憶體不足的情況。 |

參數限制與行為：

- `--tqd_kappa_base` 與 `--tqd_kappa_max` 只控制 timestep 分布，不會改寫 dataset 內的品質分數。
- `--tqd_quality_weighting` 可獨立開關；未指定時，TQD 只改變 timestep sampling，不改變 loss 權重。
- structure 高於 detail 的圖會偏向高噪聲 timestep，強化構圖與語義結構。
- detail 高於 structure 的圖會偏向低噪聲 timestep，強化臉部、材質與局部細節。
- `structure_score == detail_score` 且 `--tqd_kappa_base 2` 時，會退化回 Krea2 原本的 pre-shift logit-normal sampling。
- `--timestep_sampling tqd_krea2_shift` 不能和 `--num_timestep_buckets` 同時使用，因為後者會預先指定與樣本無關的 timestep。
- 使用 `tqd_krea2_shift` 或 `--tqd_quality_weighting` 時，每個 training cache 都必須有有效的 structure/detail 分數；分數缺漏或超出 `[0, 1]` 會直接報錯。
- `--preserve_distribution_shape` 搭配 timestep 上下限時，TQD 會保留每張圖已接受的抽樣及對應分位數。單張圖嘗試 1,000 次仍未落在範圍內會報錯，請放寬範圍或降低 `--tqd_max_skew`。
- `timestep` 品質模式使用抽樣分位數。完整區間且 `power=1` 時以解析式計算期望。非線性權重或截斷的 Beta 分布使用數值積分，截斷邊界依各解析度的 Krea2 shift 換算。搭配其他 sampler 時使用該分布的噪聲分位數。

---

## 標準訓練流程

### Step 1：快取 latents

```bash
krea2-cache-latents \
  --dataset_config dataset.toml \
  --vae models/qwen_image_vae.safetensors \
  --device cuda
```

這一步會：

- 讀取資料集圖片。
- 將圖片轉成 Qwen-Image VAE latents。
- 儲存 Krea2 訓練需要的 latent cache。

Krea2 latent 格式會走 Qwen-Image VAE normalization，圖片會轉成：

```text
(B, C, 1, H, W)
```

並 normalize 到 `[-1, 1]` 後進 VAE。

---

### Step 2：快取 text encoder outputs

```bash
krea2-cache-text \
  --dataset_config dataset.toml \
  --text_encoder models/qwen3_vl_4b.safetensors \
  --device cuda
```

這一步會：

- 讀取每張圖片的 caption。
- 使用 Qwen3-VL text encoder 編碼 prompt。
- 儲存 Krea2 DiT 需要的 selected-layer hidden-state stack。

Krea2 的 text cache 不是一般 CLIP/T5 embedding。它會保存 Qwen3-VL 多層 hidden states，形狀概念為：

```text
(B, seq, 12, 2560)
```

並且每筆資料只保存 non-padding tokens。

預設 selected layers：

```text
2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35
```

這部分不能簡化成一般 pooled embedding，否則 Krea2 DiT 的 text-fusion transformer 會吃不到正確輸入。

---

### Step 2.5：每個 epoch 重新快取 text encoder outputs（選用）

如果你希望 caption tag shuffle / dropout 在使用 text encoder cache 時仍然生效，可以在訓練時讓 trainer 於每個 epoch 開始前重建 Krea2 text encoder cache：

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --text_encoder models/qwen3_vl_4b.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --cache_te_every_epoch \
  --cache_te_shuffle_caption \
  --cache_te_caption_dropout_rate 0.1 \
  --cache_te_keep_tokens 1
```

行為：

- 在每個 epoch 的 dataloader 開始讀取前執行。
- 只有 main process 會重建 cache；DDP / multi-GPU 會在 cache 完成後同步等待。
- 每張圖的 caption 會依照 `seed + epoch + item_key` 做 deterministic augmentation。
- `--cache_te_keep_tokens` 會保留 caption 前 N 個 tag，不參與 shuffle/dropout。
- 預設用逗號 `,` 切 tag；可用 `--cache_te_caption_separator` 調整。
- 重建時會覆寫同一路徑的 `*_krea2_te.safetensors`。

常用參數：

```text
--cache_te_every_epoch
--cache_te_shuffle_caption
--cache_te_caption_dropout_rate 0.1
--cache_te_keep_tokens 1
--cache_te_caption_separator ","
--cache_te_batch_size 1
--cache_te_num_workers 8
--cache_te_device cuda
--cache_te_dtype bfloat16
```

注意：這會在每個 epoch 額外載入 Qwen3-VL text encoder 並重新 encode 全資料集；可以保留 caption 隨機性，但訓練時間會明顯增加。若 GPU VRAM 壓力太大，可用 `--cache_te_device cpu`，但速度會慢很多。

---

### Step 3：訓練 LoRA

最短推薦用法：

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --output_dir output \
  --output_name my_krea2_lora \
  --preset lora-default
```

`--preset lora-default` 會展開以下訓練預設：

```text
--sdpa
--mixed_precision bf16
--timestep_sampling shift
--weighting_scheme none
--optimizer_type adamw8bit
--learning_rate 1e-4
--gradient_checkpointing
--network_module krea2_trainer.networks.lora_krea2
--network_dim 32
--network_alpha 32
```

---

## 完整訓練範例

```bash
accelerate launch --num_cpu_threads_per_process 1 \
  -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --max_train_epochs 16 \
  --save_every_n_epochs 1 \
  --output_dir output \
  --output_name my_krea2_lora
```

等同於較完整的展開寫法：

```bash
accelerate launch --num_cpu_threads_per_process 1 \
  -m krea2_trainer.scripts.train_lora \
  --dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --sdpa \
  --mixed_precision bf16 \
  --timestep_sampling shift \
  --weighting_scheme none \
  --discrete_flow_shift 2.5 \
  --optimizer_type adamw8bit \
  --learning_rate 1e-4 \
  --gradient_checkpointing \
  --network_module krea2_trainer.networks.lora_krea2 \
  --network_dim 32 \
  --network_alpha 32 \
  --max_train_epochs 16 \
  --save_every_n_epochs 1 \
  --output_dir output \
  --output_name my_krea2_lora
```

---

## W&B logging

Krea2 Trainer 支援透過 Hugging Face Accelerate tracker 將訓練 metrics、訓練設定、sample media 與 raw Python log file 送到 Weights & Biases。

### 安裝 W&B

如果使用 `uv sync`，加上 `tracking` extra：

```bash
uv sync --extra cu128 --extra tracking
```

或在現有環境中安裝：

```bash
uv add wandb
```

第一次使用前先登入：

```bash
wandb login
```

也可以在訓練時用 `--wandb_api_key` 指定 API key，或使用環境變數 `WANDB_API_KEY`。

### 啟用 W&B

```bash
accelerate launch --num_cpu_threads_per_process 1 \
  -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --max_train_epochs 16 \
  --save_every_n_epochs 1 \
  --output_dir output \
  --output_name my_krea2_lora \
  --log_with wandb \
  --log_config \
  --log_tracker_name krea2-trainer \
  --wandb_run_name my_krea2_lora
```

會上傳的內容：

- step / epoch metrics，例如 loss、learning rate、gradient norm 等 tracker logs。
- `--log_config` 啟用後會上傳 sanitized training config；敏感 token 與本機路徑會被過濾。
- 若有設定 `--sample_prompts` 與 sample interval，sample image / video 會送到 W&B media panel。
- raw Python training log 會寫到 `train.log`，並在訓練結束時以 W&B artifact 上傳，artifact type 為 `training-log`。

### tracker config

可以用 TOML 指定 W&B project/entity/tags 等 `wandb.init()` 參數：

```toml
# wandb_tracker.toml
[wandb]
project = "krea2-trainer"
entity = "your-wandb-entity"
name = "my_krea2_lora"
tags = ["krea2", "lora"]
```

訓練時：

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  ... \
  --log_with wandb \
  --log_config \
  --log_tracker_config wandb_tracker.toml
```

### log 檔位置

如果有指定 `--logging_dir`，raw log 會與 tracker run directory 放在同一個 timestamp 子目錄：

```bash
--logging_dir logs --log_prefix krea2_
# logs/krea2_YYYYMMDDHHMMSS/train.log
```

如果只使用 `--log_with wandb`、沒有指定 `--logging_dir`，raw log 會寫到：

```text
<output_dir>/logs/YYYYMMDDHHMMSS/train.log
```

若需要同時保留 TensorBoard 與 W&B：

```bash
--logging_dir logs --log_with all --log_config
```

---

## Turbo sampling

訓練 LoRA 時，可以用 RAW DiT 訓練，但在 sample 階段暫時換成 Turbo DiT 產圖。

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --turbo_dit models/krea2/turbo.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --sample_prompts sample_prompts.txt \
  --preset lora-default \
  --output_dir output \
  --output_name my_krea2_lora
```

可選擇啟用 Turbo cache：

```bash
--turbo_dit_cache
```

注意：

```text
--turbo_dit 不可與 --blocks_to_swap 同時使用
```

原因是 block-swap offloader 有自己的 CPU master weights。外部 RAW/Turbo swap 可能導致 RAW/Turbo 權重混用，所以 trainer 會直接阻止這種組合。

---

## FP8 設定

| 模式 | 本機 launcher | Python CLI | 凍結主幹的 Linear |
| --- | --- | --- | --- |
| BF16（預設） | 兩個 FP8 開關都關閉 | 不加 FP8 參數 | BF16 計算 |
| FP8 儲存 | `ENABLE_FP8=1` | `--fp8_base --fp8_scaled` | 分塊量化，每次使用前解量化 |
| 原生 FP8 | `ENABLE_FP8_SCALED_MM=1` | `--fp8_scaled_mm` | 224 個投影的前向與輸入梯度使用 E4M3 `torch._scaled_mm` |

`--fp8_base` 會自動啟用 `--fp8_scaled`。`--fp8_scaled_mm` 會一併啟用兩者。原生模式保留 LoRA 原本的輸入和可訓練參數精度，會改變主幹的數值與回傳梯度。建議先以獨立輸出名稱做短測。

以下範例會啟動正式 TQD 訓練，請先確認資料集與快取已就緒。只想測速請用[隔離的合成快取 benchmark](docs/gb10-native-fp8.md)。

```bash
TRAIN_PERFORMANCE=throughput ENABLE_FP8_SCALED_MM=1 \
GRADIENT_CHECKPOINTING_INTERVAL=2 OUTPUT_NAME=krea2_tqd_fp8_trial \
./run_training_tqd.sh
```

---

## LoRA target layers

Krea2 預設 LoRA target 是 DiT 裡所有 `Linear` layers。

這包含：

- attention projections
- MLP layers
- text-fusion transformer
- time / text projection MLPs

預設 rank / alpha：

```bash
--network_dim 32
--network_alpha 32
```

這是 Krea2 model authors 推薦的預設方向。

### 自訂 LoRA target

可以透過 `--network_args` 使用 include / exclude patterns。

範例：排除特定模組：

```bash
--network_args "exclude_patterns=['.*\\.mlp\\..*']"
```

範例：先排除全部，再指定 include：

```bash
--network_args "exclude_patterns=['.*']" "include_patterns=['.*attn.*']"
```

---

## Advanced Optimizers 支援

本專案的標準訓練支援 [`adv_optm`](https://pypi.org/project/adv-optm/) 提供的 Advanced Optimizers。FlowCPO 不支援這些 `_adv` aliases；請使用其指南列出的 optimizer。

可用 optimizer aliases：

```text
AdamW_adv
Prodigy_adv
Adopt_adv
Lion_adv
Muon_adv
AdaMuon_adv
SignSGD_adv
SinkSGD_adv
```

### Prodigy_adv 範例

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --optimizer_type Prodigy_adv \
  --optimizer_args weight_decay=0.01 state_precision="'bf16_sr'" \
  --output_dir output \
  --output_name my_krea2_lora
```

### AdamW_adv 範例

```bash
--optimizer_type AdamW_adv \
--optimizer_args weight_decay=0.01 betas="(0.9, 0.999)" state_precision="'bf16_sr'"
```

### Lion_adv 範例

```bash
--optimizer_type Lion_adv \
--optimizer_args weight_decay=0.01 betas="(0.9, 0.99)"
```

### Muon_adv 範例

```bash
--optimizer_type Muon_adv \
--optimizer_args weight_decay=0.01
```

`--optimizer_args` 會用 Python `ast.literal_eval` 解析，所以字串值需要額外保留引號。

例如：

```bash
state_precision="'bf16_sr'"
orthogonal_gradient="'flattened'"
```

數值與 tuple 可以直接寫：

```bash
weight_decay=0.01 betas="(0.9, 0.999)"
```

---

## 自訂 optimizer class

除了內建 alias，也可以指定完整 import path。

例如：

```bash
--optimizer_type torch.optim.AdamW
```

或：

```bash
--optimizer_type adv_optm.optim.Prodigy_adv
```

如果 `--optimizer_type` 不包含 `.`，且不是內建 alias，trainer 會嘗試從 `torch.optim` 尋找同名 optimizer。

---

## sample prompts

如果要訓練中定期 sample，需要提供 sample prompt 檔案：

```bash
--sample_prompts sample_prompts.txt
```

Krea2 sample prompt 會在訓練前用 Qwen3-VL text encoder 預先編碼，然後釋放 text encoder，避免訓練期間長時間佔用 VRAM。

如果使用 `--turbo_dit`，sample 階段會：

1. 暫時把 RAW DiT base weights 換成 Turbo DiT。
2. 保留 LoRA hook 套在目前 DiT 上。
3. 用 Turbo sampling schedule 產圖。
4. sample 結束後恢復 RAW DiT weights。

---

## 容器訓練

本 repo 提供兩種 CUDA 13.0 容器工作流。兩者共用 `/workspace` 目錄契約與 `runpod/train.sh`，容器啟動後只會待命，不會自動下載模型、建立 cache 或開始訓練。

| 環境 | Container 定義 | 操作文件 |
|---|---|---|
| 本機 NVIDIA Docker | `Dockerfile`、`docker-compose.yml` | [使用 Docker Compose 在本機訓練](docs/local-docker-training.md) |
| RunPod GPU Pod | `runpod/Dockerfile` | [在 RunPod 上訓練](docs/runpod-training.md) |

本機 Docker Compose 最短流程：

```bash
docker compose up -d --build trainer
docker compose exec trainer /opt/krea2-trainer/runpod/train.sh
```

RunPod 文件涵蓋 image、Network Volume、UI、API/MCP、TQD、恢復與停止計費。設計與驗收條件保留於 [`docs/plans/2026-07-20-runpod-training-workflow.md`](docs/plans/2026-07-20-runpod-training-workflow.md)。

---

## 常見指令組合

### 使用預設 AdamW8bit

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --output_dir output \
  --output_name krea2_lora_adamw8bit
```

### 使用 Prodigy_adv

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --optimizer_type Prodigy_adv \
  --learning_rate 1.0 \
  --optimizer_args weight_decay=0.01 d_coef=1.0 state_precision="'bf16_sr'" \
  --output_dir output \
  --output_name krea2_lora_prodigy_adv
```

### 使用 fp8 scaled

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --preset lora-default \
  --fp8_base \
  --fp8_scaled \
  --output_dir output \
  --output_name krea2_lora_fp8_scaled
```

### 使用 Turbo sampling

```bash
accelerate launch -m krea2_trainer.scripts.train_lora \
  --raw_dit models/krea2/raw.safetensors \
  --turbo_dit models/krea2/turbo.safetensors \
  --vae models/qwen_image_vae.safetensors \
  --dataset_config dataset.toml \
  --sample_prompts sample_prompts.txt \
  --preset lora-default \
  --output_dir output \
  --output_name krea2_lora_turbo_sample
```

---

## 不支援範圍

第一版 standalone trainer 不支援：

- 非 Krea2 架構
- video dataset
- control / edit dataset
- full fine-tune
- GUI
- DreamBooth-style 自動資料集 wizard
- 多概念資料集編輯器

這些功能不是不能做，而是刻意不放進第一版，避免 standalone trainer 變回完整 musubi-tuner。

---

## 設計保留點

這份 trainer 保留幾個 Krea2 重要行為：

- RAW DiT training + optional Turbo sampling。
- `--turbo_dit` 與 `--blocks_to_swap` 互斥。
- Krea2 的 FP8 模式都使用縮放因子，norm、modulation、文字融合與輸出層不量化為 FP8。
- Qwen3-VL selected-layer text cache。
- Qwen-Image VAE latent cache。
- Krea2 LoRA 預設 target 全部 DiT `Linear` layers。
- LoRA output 使用 safetensors。
- shared trainer 仍負責 optimizer、scheduler、accelerate、checkpoint、metadata、save/load。

---

## 疑難排解

### `No module named adv_optm`

請安裝：

```bash
pip install adv_optm
```

程式內 import path 是：

```python
adv_optm.optim
```

### `--fp8_scaled_mm` 啟動失敗

程式會先測試目前 CUDA 與 PyTorch 能否執行兩個矩陣方向的 FP8 GEMM。測試失敗會明確報錯。可移除 `--fp8_scaled_mm` 並使用 `--fp8_base --fp8_scaled`，或將兩個環境開關都設為 `0` 回到 BF16。請勿將 `--base_weights` 與原生模式一起使用，量化後合併權重會破壞縮放關係。

### `--turbo_dit` 與 `--blocks_to_swap` 衝突

這是預期行為。Turbo sampling 需要外部替換 base weights；block swap offloader 會管理自己的 CPU master weights。兩者同時使用可能造成 RAW/Turbo 權重混用。

### 找不到 cache

請確認已依序執行：

```bash
krea2-cache-latents ...
krea2-cache-text ...
```

並確認 `dataset.toml` 的 `cache_directory` 與訓練時使用的是同一份設定。

### optimizer 字串參數解析失敗

`--optimizer_args` 使用 `ast.literal_eval`，字串需要保留 Python 字串格式。

正確：

```bash
--optimizer_args state_precision="'bf16_sr'"
```

錯誤：

```bash
--optimizer_args state_precision=bf16_sr
```

---

## 授權與來源

本專案從 musubi-tuner 抽離而來，請保留 upstream attribution 與授權資訊。

upstream README 摘要：

- `hunyuan_model` 目錄修改自 HunyuanVideo，遵循其授權。
- `hunyuan_video_1_5` 目錄修改自 HunyuanVideo 1.5，遵循其授權。
- `wan` 目錄修改自 Wan2.1，Apache License 2.0。
- `frame_pack` 目錄修改自 FramePack，Apache License 2.0。
- 其他程式碼為 Apache License 2.0，部分程式碼 copied and modified from Diffusers。

本 standalone repo 保留 `ATTRIBUTION.md` 說明來源與授權注意事項。
