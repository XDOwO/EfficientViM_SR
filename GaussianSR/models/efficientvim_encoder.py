# efficientvim_encoder.py (或者將此類添加到 efficientvim.py)
from timm.models.layers import SqueezeExcite
import torch.nn as nn
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from timm.models.vision_transformer import trunc_normal_
from models import register
from argparse import Namespace # 確保這個導入
import torch.nn.functional as F
import math
# 導入必要的類（假設您已經從 utils.py 導入）
# from efficientViM_utils import LayerNorm1D, LayerNorm2D, ConvLayer1D, ConvLayer2D, FFN, Stem, PatchMerging
# from efficientVim import EfficientViMBlock 
# ... [以及您原始代碼中的所有依賴類] ... 

class LayerNorm2D(nn.Module):
    """LayerNorm for channels of 2D tensor(B C H W)"""
    def __init__(self, num_features, eps=1e-5, affine=True):
        super(LayerNorm2D, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_features, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class LayerNorm1D(nn.Module):
    """LayerNorm for channels of 1D tensor(B C L)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm1D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized
    
    
class ConvLayer2D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm2d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer2D, self).__init__()
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None
        
        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x
    
    
class ConvLayer1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm1d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer1D, self).__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None
        
        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class FFN(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(dim, in_dim, 1, act_layer=None, bn_weight_init=0)
        
    def forward(self, x):
        x = self.fc2(self.fc1(x))
        return x

# 為了方便，我們定義一個簡單的頭部
class SegmentationHead(nn.Sequential):
    # 來自 edsr.py 的定義
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        super().__init__(conv2d, upsampling)


class HSMSSD(nn.Module):
    def __init__(self, d_model, ssd_expand=1, A_init_range=(1, 16), state_dim = 64):
        super().__init__()
        self.ssd_expand = ssd_expand
        self.d_inner = int(self.ssd_expand * d_model)
        self.state_dim = state_dim

        self.BCdt_proj = ConvLayer1D(d_model, 3*state_dim, 1, norm=None, act_layer=None)
        conv_dim = self.state_dim*3
        self.dw = ConvLayer2D(conv_dim, conv_dim, 3,1,1, groups=conv_dim, norm=None, act_layer=None, bn_weight_init=0) 
        self.hz_proj = ConvLayer1D(d_model, 2*self.d_inner, 1, norm=None, act_layer=None)
        self.out_proj = ConvLayer1D(self.d_inner, d_model, 1, norm=None, act_layer=None, bn_weight_init=0)

        A = torch.empty(self.state_dim, dtype=torch.float32).uniform_(*A_init_range)
        self.A = torch.nn.Parameter(A)
        self.act = nn.SiLU()
        self.D = nn.Parameter(torch.ones(1))
        self.D._no_weight_decay = True

    def forward(self, x):
        BATCH,C,H,W = x.shape
        
        
        BCdt = self.dw(self.BCdt_proj(x.view(BATCH,-1,H*W)).view(BATCH,-1, H, W)).flatten(2)
        B,C,dt = torch.split(BCdt, [self.state_dim, self.state_dim,  self.state_dim], dim=1) 
        A = (dt + self.A.view(1,-1,1)).softmax(-1) 
        
        AB = (A * B) 
        x = x.view(BATCH,-1,H*W)
        h = x @ AB.transpose(-2,-1) 
        
        h, z = torch.split(self.hz_proj(h), [self.d_inner, self.d_inner], dim=1) 
        h = self.out_proj(h * self.act(z)+ h * self.D)
        y = h @ C # B C N, B C L -> B C L
        
        y = y.view(BATCH,-1,H,W).contiguous()# + x * self.D  # B C H W
        return y, h



class EfficientViMBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4., ssd_expand=1, state_dim=64):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        
        self.mixer = HSMSSD(d_model=dim, ssd_expand=ssd_expand,state_dim=state_dim)  
        self.norm = LayerNorm1D(dim)
        
        self.dwconv1 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0, act_layer = nn.GELU)
        self.dwconv2 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0, act_layer = nn.GELU)
        
        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))
        
        self.alpha = nn.Parameter(0.1 * torch.ones(4,dim), requires_grad=True)
        
    def forward(self, x):
        alpha = self.alpha.view(4,-1,1,1)
        
        # DWconv1
        x = (1-alpha[0]) * x + alpha[0] * self.dwconv1(x)
        
        # HSM-SSD
        x_prev = x
        SHAPE = x.shape
        x, h = self.mixer(self.norm(x.flatten(2)).reshape(SHAPE)) 
        x = (1-alpha[1]) * x_prev + alpha[1] * x
        
        # DWConv2
        x = (1-alpha[2]) * x + alpha[2] * self.dwconv2(x)
        
        # FFN
        x = (1-alpha[3]) * x + alpha[3] * self.ffn(x)
        return x, h



class EfficientViMStage(nn.Module):
    def __init__(self, in_dim, out_dim, depth,  mlp_ratio=4.,conv=None, ssd_expand=1, state_dim=64):
        super().__init__()
        self.depth = depth
        self.blocks = nn.ModuleList([
            EfficientViMBlock(dim=in_dim, mlp_ratio=mlp_ratio, ssd_expand=ssd_expand, state_dim=state_dim) for _ in range(depth)])
        
        self.conv = conv if conv is not None else None

    def forward(self, x):
        for blk in self.blocks:
            x, h = blk(x)
            
        x_out = x
        if self.conv is not None:
            x = self.conv(x)
        return x, x_out, h


class EfficientViM(nn.Module):
    def __init__(self, in_dim=3, num_classes=1000, embed_dim=[128,256,512], depths=[2, 2, 2], mlp_ratio=4., ssd_expand=1, state_dim=[49,25,9], distillation=False, **kwargs):
        super().__init__()
        self.num_layers = len(depths)
        self.num_classes = num_classes
        self.distillation =distillation
        self.patch_embed = nn.Conv2d(in_dim, embed_dim[0], kernel_size=1, stride=1, padding=0)
        self.out_dim = 64
        # build stages
        self.stages = nn.ModuleList()
        for i_layer in range(self.num_layers):
            stage = EfficientViMStage(in_dim=int(embed_dim[i_layer]),
                               out_dim=int(embed_dim[i_layer+1]) if (i_layer < self.num_layers - 1) else None,
                               depth=depths[i_layer],
                               mlp_ratio=mlp_ratio,
                               conv=ConvLayer2D(embed_dim[i_layer], embed_dim[i_layer+1], 3, padding=1, groups=1, bn_weight_init=0, act_layer = None) if (i_layer < self.num_layers - 1) else None,
                               ssd_expand=ssd_expand,
                               state_dim = state_dim[i_layer])
            self.stages.append(stage)
                
        # Weights for multi-stage hidden-state Fusion
        self.weights = nn.Parameter(torch.ones(4))
        self.norm = nn.ModuleList([
            LayerNorm1D(embed_dim[0]),
            LayerNorm1D(embed_dim[1]),
            LayerNorm1D(embed_dim[2]),
            LayerNorm2D(embed_dim[2]),
        ])
        self.heads = nn.ModuleList([
            nn.Linear(embed_dim[0], num_classes) if num_classes > 0 else nn.Identity(),
            nn.Linear(embed_dim[1], num_classes) if num_classes > 0 else nn.Identity(),
            nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity(),
            nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity()
        ])

        if distillation:
            self.weights_dist = nn.Parameter(torch.ones(4))
            self.heads_dist = nn.ModuleList([
                nn.Linear(embed_dim[0], num_classes) if num_classes > 0 else nn.Identity(),
                nn.Linear(embed_dim[1], num_classes) if num_classes > 0 else nn.Identity(),
                nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity(),
                nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity()
            ])
        # 3. Logits Head (用於高斯核分類)
        self.segmentation_head = SegmentationHead(in_channels=64, out_channels=100)

        self.out_proj = ConvLayer2D(embed_dim[2], 64, 1, norm=LayerNorm2D, act_layer=None) # SRNO requires 64 channels output
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, LayerNorm2D):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, LayerNorm1D):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.no_grad()
    def flops(self, shape=(3, 224, 224)):
        supported_ops = {
            "aten::silu": None,  
            "aten::neg": None,  
            "aten::exp": None, 
            "aten::flip": None, 
            "aten::softmax": None,  
            "aten::sigmoid": None,  
            "aten::mul": None, 
            "aten::add": None, 
            "aten::mean": None,  
            "aten::var": None,  
            "aten::sub": None, 
            "aten::sqrt": None, 
            "aten::div": None,  
            "aten::rsub": None,  
            "aten::adaptive_avg_pool1d": None,  
        }
        import copy
        model = copy.deepcopy(self)
        model.cuda().eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
        
        del model, input

        return sum(Gflops.values()) * 1e9

    def forward(self, x):
        x = self.patch_embed(x)


        for i, stage in enumerate(self.stages):
            x, x_out, h = stage(x)

        
        x = self.out_proj(x)
        
        # 3. Logits/Softmax 處理 (仿照原 EDSR Encoder)
        logits = self.segmentation_head(x)
        B, Class, H, W = logits.shape
        
        # 將 logits 展平，應用 Gumbel Softmax
        logits = logits.permute(0, 2, 3, 1).contiguous().view(B * H * W, Class)
        
        # 訓練/推理模式下的 Gumbel Softmax
        if self.training:
            # tau=1 和 hard=False 啟用軟標籤和梯度回傳
            logits = F.gumbel_softmax(logits, tau=1, hard=False)
        else:
            # hard=True 啟用硬標籤，用於推理時選擇單一 Gaussian
            logits = F.gumbel_softmax(logits, tau=1, hard=True)
            
        # 恢復 logits 的張量形狀
        logits = logits.view(B, H, W, Class).permute(0, 3, 1, 2).contiguous()
        
        # 返回特徵和 logits
        return x, logits

    

#@register_model
@register('efficientvim-encoder')
def EfficientViM_SR(pretrained=False, **kwargs):
    model = EfficientViM(
        in_dim=3,
        embed_dim=[128,192,320],
        depths=[2,2,2],
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=[49,25,9],
        **kwargs)
    return model

@register('efficientvim-encoder_lite')
def EfficientViM_SR(pretrained=False, **kwargs):
    model = EfficientViM(
        in_dim=3,
        embed_dim=[64,86,128],
        depths=[2,2,2],
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=[49,25,9],
        **kwargs)
    return model
    
def EfficientViM_CUSTOM(pretrained=False, **kwargs):
    model = EfficientViM(
        **kwargs)
    return model

class EfficientViMEncoder(nn.Module):
    def __init__(self, args, n_class=100, embed_dim=64, depth=1):
        super(EfficientViMEncoder, self).__init__()
        
        # 參數設置 (從 edsr.py 的 args 映射過來)
        self.n_feats = args.n_feats # 對應 EDSR 的 n_feats (Feature Channel 數)
        self.n_class = n_class
        
        # 1. 淺層特徵提取 (取代 EDSR Head)
        # 使用 ConvLayer2D 保持通用性
        self.entry_conv = ConvLayer2D(args.n_colors, self.n_feats, kernel_size=3, padding=1, act_layer=nn.ReLU)

        # 2. 特徵提取主體 (使用一個或多個 EfficientViMBlock)
        # 這裡只使用一個 Stage，沒有 PatchMerging
        self.blocks = nn.ModuleList([
            EfficientViMBlock(
                dim=self.n_feats, 
                mlp_ratio=args.mlp_ratio if hasattr(args, 'mlp_ratio') else 4., 
                ssd_expand=args.ssd_expand if hasattr(args, 'ssd_expand') else 1., 
                state_dim=args.state_dim if hasattr(args, 'state_dim') else 64
            ) for _ in range(depth)
        ])
        
        # 3. Logits Head (用於高斯核分類)
        self.segmentation_head = SegmentationHead(in_channels=self.n_feats, out_channels=n_class)
        self.out_dim = self.n_feats # 輸出給 GaussianSplatter 的特徵維度

    def forward(self, x):
        # 1. 淺層特徵
        x = self.entry_conv(x)
        
        # 2. ViM Blocks 提取深度特徵
        for blk in self.blocks:
            x, _ = blk(x) # 捨棄 'h' 輸出
        
        # 3. Logits/Softmax 處理 (仿照原 EDSR Encoder)
        logits = self.segmentation_head(x)
        B, Class, H, W = logits.shape
        
        # 將 logits 展平，應用 Gumbel Softmax
        logits = logits.permute(0, 2, 3, 1).contiguous().view(B * H * W, Class)
        
        # 訓練/推理模式下的 Gumbel Softmax
        if self.training:
            # tau=1 和 hard=False 啟用軟標籤和梯度回傳
            logits = F.gumbel_softmax(logits, tau=1, hard=False)
        else:
            # hard=True 啟用硬標籤，用於推理時選擇單一 Gaussian
            logits = F.gumbel_softmax(logits, tau=1, hard=True)
            
        # 恢復 logits 的張量形狀
        logits = logits.view(B, H, W, Class).permute(0, 3, 1, 2).contiguous()
        
        # 返回特徵和 logits
        return x, logits
