import argparse
import os
import math
import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
import copy  # 確保導入 copy 模組

import datasets
import models
import utils

def batched_predict(model, inp, coord, cell, bsize):
    """分段推論以防止 OOM"""
    with torch.no_grad():
        model.gen_feat(inp)
        n = coord.shape[1]
        ql = 0
        preds = []
        while ql < n:
            qr = min(ql + bsize, n)
            pred = model.query_rgb(coord[:, ql: qr, :], cell[:, ql: qr, :])
            preds.append(pred)
            ql = qr
        pred = torch.cat(preds, dim=1)
    return pred

def run_benchmark(config, model_path, scales=[2, 6, 12]):
    # 1. 載入模型
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path)
    model = models.make(checkpoint['model'], load_sd=True).cuda()
    model.eval()

    # 2. 準備數據歸一化參數
    t = config.get('data_norm')
    inp_sub = torch.FloatTensor(t['inp']['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['inp']['div']).view(1, -1, 1, 1).cuda()
    gt_sub = torch.FloatTensor(t['gt']['sub']).view(1, 1, -1).cuda()
    gt_div = torch.FloatTensor(t['gt']['div']).view(1, 1, -1).cuda()

    print("\n" + "="*65)
    print(f"{'Scale':<8} | {'Avg PSNR':<12} | {'Time/Img (s)':<15} | {'Status'}")
    print("-" * 65)

    results = []
    for scale in scales:
        # 3. 動態解析與修改測試設定
        spec = config['test_dataset']
        dataset_args = spec['dataset']
        
        # 修正 TypeError：顯式提取 wrapper 設定
        wrapper_spec = spec['wrapper']
        wrapper_name = wrapper_spec['name']
        wrapper_args = copy.deepcopy(wrapper_spec['args'])
        
        # 強制指定目前測試倍率
        wrapper_args['scale_min'] = scale
        wrapper_args['scale_max'] = scale
        
        # 建立 DataLoader
        dataset = datasets.make(dataset_args)
        # 包裝 Wrapper，將倍率參數傳入
        dataset = datasets.make({'name': wrapper_name, 'args': {'dataset': dataset, **wrapper_args}})
        loader = DataLoader(dataset, batch_size=1, num_workers=8)

        psnrs = []
        timings = []

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Testing x{scale}", leave=False):
                # 1. 搬移資料到 GPU
                inp = batch['inp'].cuda()
                hr_gt = batch['gt'].cuda()
                
                # 2. 【核心修改】強制生成全圖網格，確保測試整張圖
                ih, iw = inp.shape[-2:]
                s = scale
                res_h, res_w = round(ih * s), round(iw * s)
                
                # 現場製作全圖座標與 cell
                coord = utils.make_coord((res_h, res_w)).cuda()
                coord = coord.unsqueeze(0).repeat(inp.shape[0], 1, 1)
                
                cell = torch.ones_like(coord[:, :, :2])
                cell[:, :, 0] *= 2. / res_h
                cell[:, :, 1] *= 2. / res_w

                # 3. 執行推論與計時
                inp_norm = (inp - inp_sub) / inp_div
                
                torch.cuda.synchronize()
                start_t = time.time()
                
                # 使用 batched_predict，傳入我們剛剛手動產生的 coord
                pred = batched_predict(model, inp_norm, coord, cell, bsize=30000)
                
                torch.cuda.synchronize()
                end_t = time.time()
                timings.append(end_t - start_t)

                # 4. 【核心修改】模仿官方 test.py 的維度轉置邏輯
                pred = pred * gt_div + gt_sub
                pred.clamp_(0, 1)
                
                # 重新拼成圖片形狀 (B, H, W, C) 並轉置為 (B, C, H, W)
                shape = [inp.shape[0], res_h, res_w, 3]
                pred = pred.view(*shape).permute(0, 3, 1, 2).contiguous()
                gt = hr_gt.view(*shape).permute(0, 3, 1, 2).contiguous()

                # 5. 使用官方標準計算 PSNR
                res = utils.calc_psnr(pred, gt, dataset='div2k', scale=s)
                psnrs.append(res.item())

        avg_psnr = np.mean(psnrs)
        avg_time = np.mean(timings)
        print(f"x{scale:<7} | {avg_psnr:<12.4f} | {avg_time:<15.4f} | Success")
        results.append((scale, avg_psnr, avg_time))

    print("="*65)
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--model')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    # 讀取 YAML
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    # 執行測試
    run_benchmark(config, args.model, scales=[2, 6, 12])