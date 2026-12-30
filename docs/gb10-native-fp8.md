# GB10 上的 Krea2 原生 FP8

本機測得，維持相同的 gradient checkpointing 間隔，原生 FP8 讓編譯後的 **單步時間減少約 23%～25%**。每層都做 checkpoint 時，舊版 FP8 儲存模式比 BF16 慢 7.3%。把原生 FP8 和間隔 2 一起開啟，從每步 6.112 秒降到 4.094 秒，時間減少 33.0%，峰值從 28.69 增至 29.63 GiB。

## 如何選擇

- **想維持接近原本的峰值**，先試 `ENABLE_FP8_SCALED_MM=1 TRAIN_PERFORMANCE=throughput GRADIENT_CHECKPOINTING_INTERVAL=2`。
- **記憶體優先**，用原生 FP8、間隔 1。此測試只用了 17.29 GiB。
- **單步時間優先**，可試間隔 4 或 28。間隔 28 僅重算第 0 層，這組的峰值為 41.97 GiB。實際需求還會隨 batch、長寬比、文字長度與取樣設定改變。
- **要沿用既有的訓練精度**，保持原本的 FP8 開關不變。原生模式預設關閉。評估訓練品質時請使用新輸出名稱，保留 BF16 對照組。

在 `run_training.sh` 或 `run_training_tqd.sh` 前設定上述環境變數。`ENABLE_COMPILE=0` 會覆蓋 throughput 模式。Python CLI 在原本的 `--mixed_precision bf16 --gradient_checkpointing` 上加 `--fp8_scaled_mm --gradient_checkpointing_interval 2` 即可選用原生運算和間隔 2，另加 `--compile --compile_mode max-autotune-no-cudagraphs` 才會啟用編譯。

## 固定條件的完整訓練步

| 執行方式 | 間隔 | 精度 | 中位數（秒） | p95（秒） | 峰值（GiB） | 相同間隔與執行方式下對 BF16 的時間變化 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| compiled | 1 | BF16 | 6.112 | 6.117 | 28.69 | 基準 |
| compiled | 1 | FP8 儲存 | 6.560 | 6.568 | 20.94 | +7.3% |
| compiled | 1 | 原生 FP8 | 4.712 | 4.716 | 17.29 | -22.9% |
| compiled | 2 | BF16 | 5.311 | 5.332 | 41.01 | 基準 |
| compiled | 2 | 原生 FP8 | 4.094 | 4.098 | 29.63 | -22.9% |
| compiled | 4 | BF16 | 4.964 | 5.082 | 47.65 | 基準 |
| compiled | 4 | 原生 FP8 | 3.722 | 3.732 | 36.28 | -25.0% |
| compiled | 28 | BF16 | 4.498 | 5.082 | 53.35 | 基準 |
| compiled | 28 | 原生 FP8 | 3.465 | 3.487 | 41.97 | -23.0% |
| eager | 1 | BF16 | 8.078 | 8.096 | 28.68 | 基準 |
| eager | 1 | 原生 FP8 | 6.784 | 6.800 | 17.38 | -16.0% |

每組使用一個新程序，載入真正的 `krea2_raw_bf16.safetensors`。輸入為四筆固定合成 latent 與 96 token 文字快取，1024×1024、batch 1、SDPA、rank 32、alpha 16、Adopt_adv、seed 741。TQD 使用 `tqd_krea2_shift`、`quality_mode=timestep`、`max_skew=0.42`、`quality_norm=auto`，各筆分數均為 (0.8, 0.3)。未開啟 block swap、CPU activation offload 或預覽。

硬體為 [NVIDIA GB10](https://developer.nvidia.com/cuda/gpus)，運算能力 12.1，PyTorch 2.12.1+cu130。編譯組使用 `max-autotune-no-cudagraphs`，dynamic 設為 auto。每組暖機 4 步，取之後連續 8 步，p95 以最近秩計算，此樣本數下相當於最大值。從訓練流程原有的 loss 同步點計時，涵蓋前向、反向和 optimizer 更新。載入、首次編譯及最後存檔不計入單步時間。峰值為量測區間的 PyTorch CUDA peak allocated，整機共用記憶體及 allocator 保留空間另計。

[逐步結果與環境紀錄](benchmarks/gb10-native-fp8.json) 包含所有量測步與 12 步的 loss。每組均驗證凍結底模不在 optimizer 內、無底模梯度、底模版本及檔案資訊不變、匯出的 LoRA 有更新且數值有限。以上為短測，無法推估整個 epoch 的編譯成本或長期收斂。

## 運算與保護條件

本機的 [Linear 實作](../src/krea2_trainer/modules/fp8_scaled_mm.py) 量化 28 層中每層 8 個投影。權重在載入時轉為 E4M3，每個矩陣有一個 FP32 縮放因子。前向動態量化輸入，反向以獨立縮放因子量化輸出梯度。兩次乘法分別為 `X @ W.T` 與 `dY @ W`，作為凍結投影對前面 LoRA 的近似梯度。LoRA 分支仍取得原本的輸入。其餘底模張量採用與標準 BF16 載入一致的精度。

- 在這台 GB10 上，CUDA profiler 對單一 `4192 × 6144` 輸入、`6144 × 6144` 權重記錄到兩次 `aten::_scaled_mm` 和兩個 `nvjet_sm121_qqtst_mma` 核心。前向和輸入梯度在 eager 與編譯模式的這個個案逐值相符。完整訓練計時未啟用 profiler。
- 本機 PyTorch 的 `torch._scaled_mm` 沒有直接可用的 autograd 導數。顯式反向透過 `torch.library.custom_op` 讓 cuBLASLt 直接讀取原本的列主序權重，避免 Inductor 為反向準備整份轉置。未編譯模式有 Triton 時會融合除法、飽和與轉型，沒有 Triton 時改用 PyTorch 張量運算。
- 啟動前會用固定的非隨機輸入探測兩個方向。若裝置或版本不支援，就會明確報錯。可用 `ENABLE_FP8=1 ENABLE_FP8_SCALED_MM=0` 回到舊版分塊儲存，或把兩者都設為 `0` 回到 BF16。原生模式不支援載入後以 `--base_weights` 合併已量化的權重。
- RAW 檔案為 26,283,332,608 bytes。BF16 凍結參數為 25,640,146,072 bytes，原生 FP8 為 13,485,053,080 bytes，另有 224 個 FP32 縮放因子共 896 bytes。這些數字衡量儲存大小，實際記憶體流量還包括 activation、梯度和量化操作。
- 舊版 FP8 保留非量化參數的原始 dtype，包含部分 FP32 張量。舊、新兩種 FP8 的差異同時包含縮放粒度、非量化參數精度與 GEMM 路徑。請以同間隔的 BF16 作為主要速度基準。

## 數值對照

本節另行啟用確定性運算，使用同一份 RAW、相同初始 LoRA 和固定合成輸入，分別在三個噪聲強度做一次前向與反向。表中的梯度涵蓋全部 LoRA up 投影。在這個初始化點，up 為零，down 的梯度也為零。

| 噪聲強度 | 輸出 cosine | 輸出相對 L2 | 梯度 cosine | 梯度相對 L2 |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.99986 | 1.82% | 0.96875 | 32.11% |
| 0.60 | 0.99977 | 2.15% | 0.97313 | 23.13% |
| 0.90 | 0.99888 | 5.28% | 0.96341 | 35.83% |

FP8 改變了梯度大小及方向。這些數字只能檢查當下的差異，不能保證正式資料畫質、長期訓練或其他 GPU 會有同樣結果。

另以相同的原生 FP8 權重、噪聲強度 0.60、間隔 2 測試 H2D-only 串流。第 3、10、17、24 層共用兩個 GPU 緩衝區，串流的層一律重算。確定性運算下，串流及串流搭配 CPU 卸載兩種設定的前向輸出與 LoRA up 梯度，和常駐 GPU、間隔 1 的結果逐值一致。一般訓練沒有強制啟用確定性運算。

## 重跑

在專案根目錄啟用已安裝相依套件的環境。benchmark 要求每次使用新輸出目錄，只建立合成快取與測試 LoRA。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled TORCHINDUCTOR_COMPILE_THREADS=2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dit="$PWD/workspace/models/diffusion_models/krea2_raw_bf16.safetensors"
work="$(mktemp -d)"

for precision in bf16 fp8-storage fp8-mm; do
  .venv/bin/python scripts/benchmark_fresh_training.py \
    --dit "$dit" --output "$work/$precision" --variant compiled \
    --precision "$precision" --training-mode tqd --resolution 1024 \
    --checkpoint-interval 1 --warmup 4 --steps 8 || break
done

.venv/bin/python scripts/compare_fp8_gradients.py --dit "$dit" --deterministic
```

將 `--checkpoint-interval` 改成 2、4 或 28 即可重測其他間隔。使用 `--variant eager` 可測未編譯模式。梯度腳本可加 `--include-storage` 一起比較舊版模式。
