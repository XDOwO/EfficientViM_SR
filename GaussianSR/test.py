import argparse
import os
import math
import time  # 導入時間模組
from functools import partial
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import utils
from utils import make_coord

torch.backends.cudnn.enabled = False
os.environ['PYTORCH_ALLOC_CONF'] = 'max_split_size_mb:1024'

def make_coord_and_cell(img, scale):
    scale = int(scale)
    h, w = img.shape[-2:]
    h, w = h * scale, w * scale
    coord = make_coord((h, w)).cuda()
    cell = torch.ones_like(coord)
    cell[:, 0] *= 2 / h
    cell[:, 1] *= 2 / w
    return coord.unsqueeze(0), cell.unsqueeze(0)


def batched_predict(model, inp, coord, scale, cell, bsize):
    with torch.no_grad():
        model.gen_feat(inp)
        n = coord.shape[1]
        ql = 0
        preds = []
        while ql < n:
            qr = min(ql + bsize, n)
            pred = model.query_rgb(coord[:, ql: qr, :].contiguous(), scale.contiguous(), cell[:, ql: qr, :].contiguous())
            preds.append(pred)
            ql = qr
        pred = torch.cat(preds, dim=1)
    return pred


def eval_psnr(loader, model, data_norm=None, eval_type=None, eval_bsize=None,
              verbose=False, scale_max=4, window_size=0):
    model.eval()

    if data_norm is None:
        data_norm = {
            'inp': {'sub': [0], 'div': [1]},
            'gt': {'sub': [0], 'div': [1]}
        }
    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).cuda()
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, 1, -1).cuda()
    gt_div = torch.FloatTensor(t['div']).view(1, 1, -1).cuda()

    if eval_type is None:
        metric_fn = utils.calc_psnr
    elif eval_type.startswith('div2k'):
        scale = int(eval_type.split('-')[1])
        metric_fn = partial(utils.calc_psnr, dataset='div2k', scale=scale)
    elif eval_type.startswith('benchmark'):
        scale = int(eval_type.split('-')[1])
        metric_fn = partial(utils.calc_psnr, dataset='benchmark', scale=scale)
    else:
        raise NotImplementedError

    val_res = utils.Averager()
    
    # --- 新增計時相關變數 ---
    total_time = 0
    count = 0
    # ----------------------

    pbar = tqdm(loader, leave=False, desc='val')
    for i, batch in enumerate(pbar):
        for k, v in batch.items():
            batch[k] = v.cuda()

        inp = (batch['inp'] - inp_sub) / inp_div
        
        # 同步 GPU 以確保計時準確
        torch.cuda.synchronize()
        start_time = time.time()
        # SwinIR Evaluation - reflection padding
        if window_size != 0:
            _, _, h_old, w_old = inp.size()
            h_pad = (h_old // window_size + 1) * window_size - h_old
            w_pad = (w_old // window_size + 1) * window_size - w_old
            inp = torch.cat([inp, torch.flip(inp, [2])], 2)[:, :, :h_old + h_pad, :]
            inp = torch.cat([inp, torch.flip(inp, [3])], 3)[:, :, :, :w_old + w_pad]
            
            coord = utils.make_coord((scale*(h_old+h_pad), scale*(w_old+w_pad))).unsqueeze(0).cuda()
            cell = torch.ones_like(coord)
            cell[:, :, 0] *= 2 / inp.shape[-2] / scale
            cell[:, :, 1] *= 2 / inp.shape[-1] / scale
        else:
            h_pad = 0
            w_pad = 0
            
            coord = batch['coord']
            cell = batch['cell']

        if eval_bsize is None:
            with torch.no_grad():
                pred = model(inp, batch['coord'], batch['scale'], batch['cell'])
        else:
            pred = batched_predict(model, inp, batch['coord'], batch['scale'], batch['cell'], eval_bsize)

        # 同步 GPU 結束計時
        torch.cuda.synchronize()
        end_time = time.time()
        
        # 排除第一張圖 (Warm-up)，從第二張開始累計時間
        if i > 0:
            total_time += (end_time - start_time)
            count += 1

        pred = pred * gt_div + gt_sub
        pred.clamp_(0, 1)

        if eval_type is not None:  # reshape for shaving-eval
        # gt reshape
            ih, iw = batch['inp'].shape[-2:]
            s = math.sqrt(batch['coord'].shape[1] / (ih * iw))
            shape = [batch['inp'].shape[0], round(ih * s), round(iw * s), 3]
            batch['gt'] = batch['gt'].view(*shape) \
                .permute(0, 3, 1, 2).contiguous()
            
            # prediction reshape
            ih += h_pad
            iw += w_pad
            s = math.sqrt(coord.shape[1] / (ih * iw))
            shape = [batch['inp'].shape[0], round(ih * s), round(iw * s), 3]
            pred = pred.view(*shape) \
                .permute(0, 3, 1, 2).contiguous()
            pred = pred[..., :batch['gt'].shape[-2], :batch['gt'].shape[-1]]

        res = metric_fn(pred, batch['gt'])
        val_res.add(res.item(), inp.shape[0])

        if verbose:
            pbar.set_description('val {:.4f}'.format(val_res.item()))

    # 計算平均推論時間
    avg_inference_time = total_time / count if count > 0 else 0
    
    return val_res.item(), avg_inference_time

def parse_data_path(path_input):
    """
    自定義邏輯：判斷輸入的字串是一個路徑還是兩個。
    支援格式：
    1. 單路徑: "path/to/hr"
    2. 雙路徑: "path/to/lr path/to/hr" (用空白分隔)
    """
    parts = path_input.split()
    if len(parts) >= 2:
        return 'paired-image-folders', {'root_path_1': parts[0], 'root_path_2': parts[1]}, "Paired (LR/HR)"
    else:
        return 'image-folder', {'root_path': parts[0]}, "Single (Auto-downsample)"

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', help='輸入多個 .pth 權重路徑', required=True)
    
    # 分成三個獨立參數
    parser.add_argument('--dataset_path1', help='對應 x2 的路徑 (1個或2個)', required=True)
    parser.add_argument('--dataset_path2', help='對應 x6 的路徑 (1個或2個)', required=True)
    parser.add_argument('--dataset_path3', help='對應 x12 的路徑 (1個或2個)', required=True)
    
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # 綁定配置檔案與對應的輸入參數
    tasks = [
        ('configs/test/test-div2k-2.yaml', args.dataset_path1),
        ('configs/test/test-div2k-6.yaml', args.dataset_path2),
        ('configs/test/test-div2k-12.yaml', args.dataset_path3)
    ]

    for model_path in args.models:
        print(f"\n" + "="*75)
        print(f"🔎 正在評估模型: {model_path}")
        print("="*75)

        # 載入模型
        checkpoint = torch.load(model_path, map_location='cpu')
        model_spec = checkpoint['model']
        model = models.make(model_spec, load_sd=True).cuda()

        for config_path, raw_path in tasks:
            if not os.path.exists(config_path):
                continue

            with open(config_path, 'r') as f:
                config = yaml.load(f, Loader=yaml.FullLoader)

            # 解析路徑模式
            d_name, d_args, d_mode = parse_data_path(raw_path)
            
            # 強制覆蓋 YAML 設定
            spec = config['test_dataset']
            spec['dataset']['name'] = d_name
            spec['dataset']['args'] = d_args
            
            # 如果是單路徑，強制切換 Wrapper
            if d_name == 'image-folder':
                spec['wrapper']['name'] = 'sr-implicit-downsampled'
                spec['wrapper']['args']['sample_q'] = None
            else:
                spec['wrapper']['name'] = 'sr-implicit-paired'

            # 建立 Dataset 與 Loader
            dataset = datasets.make(spec['dataset'])
            dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
            loader = DataLoader(dataset, batch_size=spec['batch_size'],
                                num_workers=8, pin_memory=True)

            print(f"\n[Config: {config_path}]")
            print(f"模式: {d_mode} | 路徑: {raw_path}")
            
            with torch.no_grad():
                psnr_res, avg_time = eval_psnr(
                    loader, model,
                    data_norm=config.get('data_norm'),
                    eval_type=config.get('eval_type'),
                    eval_bsize=config.get('eval_bsize'),
                    verbose=True
                )
                
                print(f"✨ PSNR: {psnr_res:.4f} | 推論時間: {avg_time:.4f} s/img")

    print("\n" + "="*75)
    print("✅ 所有批次測試已完成。")