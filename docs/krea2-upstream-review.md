# Krea2 移植後的上游改動

本次比對固定在 musubi-tuner [`f8a1b03`](https://github.com/kohya-ss/musubi-tuner/tree/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/krea2)（2026-09-27）。對 GB10 訓練直接有用的是文字位置編號、checkpoint 卸載、解量化型別與預覽排程修正。上游 Krea2 的 [FP8 載入器](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/krea2/krea2_utils.py#L114-L123) 仍指定 `use_scaled_mm=False`。本機的 [原生 FP8 GEMM](gb10-native-fp8.md) 是本專案另行實作。

## 比對基準

本機最早提交 `8bf8b7c`（2026-07-10）未記錄精確的來源 SHA。把套件名 `musubi_tuner` 換成 `krea2_trainer` 後，初版的 `krea2_encoder.py`、`krea2_mmdit.py`、`krea2_sampling.py`、`krea2_utils.py` 和 `networks/lora_krea2.py` 與上游 [`20fa1d4`](https://github.com/kohya-ss/musubi-tuner/tree/20fa1d43b5ae006345ad984873f17564b41a984b/src/musubi_tuner/krea2) 及 [`8934cfb`](https://github.com/kohya-ss/musubi-tuner/tree/8934cfbbb4b9bcfa8071ce209129f0c5eb5df2e6/src/musubi_tuner/krea2) 逐位元相同。獨立版訓練入口當時已有本機改動。

在這段期間，上游改動了 Krea2 目錄內的 encoder、MMDiT、utils，以及目錄外的訓練入口與說明文件。`krea2_sampling.py`、LoRA 目標定義與兩個 Krea2 快取入口沒有變動。下列清單也包含影響 Krea2 的共用模組。

## 已套用並驗證

| 上游改動 | 本機處理與驗證 |
| --- | --- |
| [Qwen3-VL 位置編號](https://github.com/kohya-ss/musubi-tuner/commit/b3f3d65d1ab294c71894866afd3cfd52073f34ab) | 依 attention mask 顯式建立 `position_ids`，讓範本後綴接在最後一個有效 token 後。用已固定的 Transformers 4.57.6 與本機 Huihui Qwen3-VL 4B 做對照，兩筆合成輸入合計 110 個有效 token，12 層 BF16 輸出逐值相同。未驗證整個套件在 Transformers 5.x 上執行。 |
| [CPU activation offload](https://github.com/kohya-ss/musubi-tuner/commit/062e3198703135cae38e223c9a59fec3219b8163) | `--gradient_checkpointing_cpu_offload` 原先在 Krea2 被忽略。本機使用 `save_on_cpu` 搬移 checkpoint 保存的輸入，保留 GPU 上的輸出供下一層使用，支援本機的選擇性 checkpoint。CUDA 測試確認實際傳輸及梯度一致。 |
| [FP8 解量化後的型別](https://github.com/kohya-ss/musubi-tuner/commit/2ff7c68f1c54078b37043cf6c8acda4cc46867d1) | 未使用 autocast 時，解量化權重與 bias 跟隨輸入型別。以 FP32 縮放因子和 BF16 輸入重現並修正。 |
| [避免重複預覽](https://github.com/kohya-ss/musubi-tuner/commit/9a72ea3323defadc832a3795531ddb9d819d1f40) | 同一個 optimizer step 只取樣一次。小型完整訓練測試涵蓋第 2 步同時到達 epoch 結尾、儲存及續訓。 |
| [暖機後進度條](https://github.com/kohya-ss/musubi-tuner/commit/b463442bace89288f96af5f0dce3cd4e7110274f) | 第一次更新完成後才重設速率計時，保留已完成的步數，避免把第一步顯示成數百步／秒。效能表直接量測完整步與步之間的時間。 |

## 可獨立評估的功能

1. **需要頻繁預覽時，優先考慮 [Turbo LoRA](https://github.com/kohya-ss/musubi-tuner/commit/f3769fe340e1a2b6e92e9981724487b541c644a3)。** 上游只在取樣時啟用另一個凍結的 LoRA，支援 block swap，省下反覆載入整份 Turbo 的成本。需額外取得 RAW 與 Turbo 之間的近似 delta，與 `--turbo_dit` 互斥。它不直接加快一般訓練步。本機仍使用完整 Turbo checkpoint。
2. **要支援缺乏 FP8 硬體的 GPU 時，再評估 [ConvRot INT8](https://github.com/kohya-ss/musubi-tuner/commit/fe4818daf4e41bc6d98959a35f55627f07f70d90)。** 上游也加入 [ComfyUI 預量化檔載入](https://github.com/kohya-ss/musubi-tuner/commit/da167e7a4174e63b38b01c17a254a3f363d42419)。加速路徑依賴 Triton，預設反向計算用 BF16。它和 FP8、完整 Turbo 換模互斥。上游[效能表](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/docs/krea2.md#L197-L216)沒有 GB10 原生 FP8 對照。
3. **保留本機訓練功能。** 本機的原生 GQA、影像 token RoPE、不同長度文字的 SDPA 處理、間隔式 checkpoint、TQD 與偏好訓練都會受整檔替換影響。後續同步建議逐項移植，並以本機測試及相同訓練設定重測。
