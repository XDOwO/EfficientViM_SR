# EfficientViM-LIIF 測試評估指南
## 📂 資料夾與權重配置
要記得把dataset放在對應位置

* **測試資料集**：`./load/archive/DIV2K_valid_HR/DIV2K_valid_HR` (存放 100 張 DIV2K 驗證集原圖)
* **EfficientVim模型權重**：`./epoch-best.pth`
* **原版 LIIF 權重**：`./edsr-baseline-liif.pth` (與官方架構匹配)

## 🚀 測試執行指令

統一使用 `test_benchmark.py` 進行測試，該程式會自動跑完 **2倍、6倍、12倍** 的全圖測試。

### 1. 執行EfficientVim模型測試 (EfficientViM-LIIF)
```bash
python test_benchmark.py --config test_train.yaml --model epoch-best.pth --gpu 4
```
### 2. 執行原版 LIIF 測試 (EDSR-Baseline-LIIF)
```bash
python test_benchmark.py --config liif_test.yaml --model edsr-baseline-liif.pth --gpu 4
```