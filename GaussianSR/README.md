# GaussianSR 

### 1. 執行測試指令
使用 `test.py` 進行批次測試。此腳本會依序載入模型，並針對指定的三個倍率（通常為 x2, x3, x4）進行驗證。

**範例指令：**
```bash
python test.py --models ./save/edsr-baseline-gaussiansr/baseline.pth ./save/best/epoch-best_lite.pth \
  --dataset_path1 "./DIV2K/DIV2K_valid_LR_bicubic/X2 ./DIV2K/DIV2K_valid_HR" \
  --dataset_path2 ./DIV2K/DIV2K_valid_HR \
  --dataset_path3 ./DIV2K/DIV2K_valid_HR \
  --gpu 0
