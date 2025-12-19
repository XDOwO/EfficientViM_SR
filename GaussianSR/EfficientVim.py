# ==============================================================================
# 1. 確保 utils.py 中的類已導入或定義 (假設您已處理好導入)
# ==============================================================================
from timm.models.layers import SqueezeExcite
import torch.nn as nn
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from timm.models.vision_transformer import trunc_normal_

# 假設您將 LayerNorm1D, LayerNorm2D, ConvLayer1D, ConvLayer2D, FFN, HSMSSD
# 定義在當前的腳本或 utils.py 中

# 由於您沒有提供完整的 utils.py 內容，我假設所有 util 類已在當前環境中定義。
# 為了程式碼的完整性，我將它們留在頂部。

# 假設 LayerNorm2D, LayerNorm1D, ConvLayer2D, ConvLayer1D, FFN, Stem, PatchMerging 
# 都已定義在 efficientViM_utils 中。
# HSMSSD, EfficientViMBlock, EfficientViMStage, EfficientViM 都在 efficientVim.py 中。

class LayerNorm2D(nn.Module):
    """LayerNorm for channels of 2D tensor(B C H W)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm2D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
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


class Stem(nn.Module):
    def __init__(self,  in_dim=3, dim=96):
        super().__init__()
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, dim // 8, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 8, dim // 4, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 4, dim // 2, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 2, dim, kernel_size=3, stride=2, padding=1, act_layer=None))

    def forward(self, x):
        x = self.conv(x)
        return x

class PatchMerging(nn.Module):
    def __init__(self,  in_dim, out_dim, ratio=4.0):
        super().__init__()
        hidden_dim = int(out_dim * ratio)
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, hidden_dim, kernel_size=1),
            ConvLayer2D(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, groups=hidden_dim),
            SqueezeExcite(hidden_dim, .25),
            ConvLayer2D(hidden_dim, out_dim, kernel_size=1, act_layer=None)
        )
        
        self.dwconv1 = ConvLayer2D(in_dim, in_dim, 3, padding=1, groups=in_dim, act_layer=None)
        self.dwconv2 = ConvLayer2D(out_dim, out_dim, 3, padding=1, groups=out_dim, act_layer=None)

    def forward(self, x):
        x = x + self.dwconv1(x)
        x = self.conv(x)
        x = x + self.dwconv2(x)
        return x
# ==============================================================================
# 2. 重新定義 EfficientViM (修改為 EfficientViM_SR)
# ==============================================================================

class EfficientViM_SR(nn.Module):
    """
    修改後的 EfficientViM 架構，適應單階段超解析度任務 (類似 EDSR)。
    移除了 Stem，只使用一個 EfficientViMBlock。
    """
    def __init__(self, 
                 in_dim=3, 
                 out_dim=3, # 輸出 RGB 圖像
                 embed_dim=64, # 嵌入維度
                 depth=4, # 塊的數量 (單一 stage 的深度)
                 mlp_ratio=4., 
                 ssd_expand=1., 
                 state_dim=64, 
                 upscale_factor=4, # 超解析度放大倍數 (例如 2, 3, 4)
                 **kwargs):
        
        super().__init__()
        self.upscale_factor = upscale_factor

        # 1. Patch 提取 / 初始特徵提取 (取代 Stem)
        # 類似 EDSR 的 Conv 層用於提取淺層特徵
        self.entry_conv = ConvLayer2D(in_dim, embed_dim, kernel_size=3, padding=1, act_layer=nn.LeakyReLU)
        
        # 2. 特徵提取主體 (單一 Stage，包含多個 EfficientViMBlock)
        # 這裡只使用一個 Stage，且沒有 Downsample
        self.blocks = nn.ModuleList([
            EfficientViMBlock(dim=embed_dim, mlp_ratio=mlp_ratio, ssd_expand=ssd_expand, state_dim=state_dim) 
            for _ in range(depth)
        ])
        
        # 3. 過渡層 (將殘差輸出添加到淺層特徵)
        # 類似 EDSR 的 Long Skip Connection
        self.mid_conv = ConvLayer2D(embed_dim, embed_dim, kernel_size=3, padding=1, act_layer=None)
        
        # 4. 重建 Head (超解析度輸出)
        # 使用 Sub-pixel convolution (PixelShuffle) 進行上採樣
        if upscale_factor > 1:
            self.upsampler = nn.Sequential(
                ConvLayer2D(embed_dim, embed_dim * (upscale_factor**2), kernel_size=3, padding=1, act_layer=None),
                nn.PixelShuffle(upscale_factor)
            )
        else:
            self.upsampler = nn.Identity()

        # 5. 輸出層
        self.output_conv = ConvLayer2D(embed_dim, out_dim, kernel_size=3, padding=1, act_layer=None)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (LayerNorm2D, LayerNorm1D, nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 淺層特徵提取
        x_lr = self.entry_conv(x)
        x_residual = x_lr
        
        # 深度特徵提取 (ViM Blocks)
        for blk in self.blocks:
            # EfficientViMBlock 輸出 x 和 h，這裡只需要 x
            x_residual, _ = blk(x_residual) 
            
        # Long Skip Connection (殘差學習)
        x_residual = self.mid_conv(x_residual)
        x_mid = x_lr + x_residual
        
        # 上採樣
        x_up = self.upsampler(x_mid)
        
        # 重建輸出 (SR Image)
        x_sr = self.output_conv(x_up)
        
        return x_sr

# ==============================================================================
# 3. 實例化函式 (例如，EfficientViM_M4 的 SR 版本)
# ==============================================================================

# 注意：這裡不再使用 mmdet 的 BACKBONES 註冊，因為它已變成一個完整的 SR 模型。

def EfficientViM_SR_M4(pretrained=False, upscale_factor=4, **kwargs):
    """
    基於 EfficientViM_M4 參數的超解析度模型。
    """
    model = EfficientViM_SR(
        in_dim=3,
        out_dim=3,
        embed_dim=224, # 取 EfficientViM_M4 的第一個 embed_dim
        depth=3 + 4 + 2, # 通常 SR 模型會將所有 Block 放在一個 Stage，總深度
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=64, # 通常只取 Stage 1 的 state_dim 或設為單一值
        upscale_factor=upscale_factor,
        **kwargs)
        
    # 如果需要，可以在這裡載入預訓練權重
    if pretrained:
        print("Warning: Pretrained loading logic for SR model might need adjustment based on checkpoint structure.")
        # ... (如果需要載入，請自行實作)
        
    return model

