#!/bin/bash

# Ensure using conda environment's python
PYTHON_CMD="python3"  # or use: conda run -n EfficientViM python

# Example 1: Test EDSR model
$PYTHON_CMD test.py \
    --dataset-path ./DIV2k/DIV2K_valid_HR \
    --output-dir ./results_edsr \
    --scales 2 4 8 \
    --model-paths ./baseline/srno-edsr-baseline.pth \
    --model-names "EDSR-Baseline" \
    --model edsr \
    --gpu 0 \
    --batch

# Example 2: Test EfficientViM (full model)
python test.py \
    --dataset-path ./DIV2k/DIV2K_valid_HR \
    --output-dir ./results_evm \
    --scales 2 4 8 \
    --model-paths ./results_finetune/srno_encoded.pth \
    --model-names "EfficientViM-Full" \
    --model efficientvim \
    --gpu 0 \
    --batch

# Example 3: Test EfficientViM-Lite with custom architecture
python test.py \
    --dataset-path ./DIV2k/DIV2K_valid_HR \
    --output-dir ./results_evm_lite \
    --scales 2 4 8 \
    --model-paths ./results_lite_finetune/srno_encoded.pth \
    --model-names "EfficientViM-Lite" \
    --model efficientvim \
    --embed_dim 64 96 128 \
    --depths 2 2 2 \
    --state_dim 49 25 9 \
    --gpu 0 \
    --batch

# Example 4: Compare multiple models with different architectures
python test.py \
    --dataset-path ./DIV2k/DIV2K_valid_HR \
    --output-dir ./comparison_results \
    --scales 12 24 \
    --model-paths \
        ./baseline/srno-edsr-baseline.pth \
        ./results_finetune/srno_encoded.pth \
        ./results_lite_finetune/srno_encoded.pth \
    --model-names \
        "EDSR-Baseline" \
        "EfficientViM-Full" \
        "EfficientViM-Lite" \
    --model-types \
        edsr \
        efficientvim \
        efficientvim \
    --model-configs \
        "" \
        "embed_dim:128,192,320;depths:2,2,2;state_dim:49,25,9" \
        "embed_dim:64,96,128;depths:2,2,2;state_dim:49,25,9" \
    --gpu 4 \
    --batch

# Example 5: Single image mode with EDSR
python test.py \
    --input lr6x.png \
    --output sr_edsr.png \
    --path ./baseline/srno-edsr-baseline.pth \
    --scale 5 \
    --model edsr \
    --gpu 0 \
    --batch

# Example 6: Single image mode with EfficientViM-Lite
python test.py \
    --input lr4x.png \
    --output sr_evm_lite.png \
    --path ./results_lite_finetune/srno_encoded.pth \
    --scale 4 \
    --model efficientvim \
    --embed_dim 64 96 128 \
    --depths 2 2 2 \
    --state_dim 49 25 9 \
    --gpu 0 \
    --batch

