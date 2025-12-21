import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import numpy as np

from models.galerkin import simple_attn
from timm.models import register_model


def make_coord(shape, ranges=None, flatten=True):
    """ Make coordinates at grid centers.
    """
    coord_seqs = []
    for i, n in enumerate(shape):
        if ranges is None:
            v0, v1 = -1, 1
        else:
            v0, v1 = ranges[i]
        r = (v1 - v0) / (2 * n)
        seq = v0 + r + (2 * r) * torch.arange(n).float()
        coord_seqs.append(seq)
    #ret = torch.stack(torch.meshgrid(*coord_seqs), dim=-1)
    ret = torch.stack(torch.meshgrid(*coord_seqs,indexing='ij'), dim=-1)
    if flatten:
        ret = ret.view(-1, ret.shape[-1])
    return ret

@register_model
class SRNO(nn.Module):

    def __init__(self, encoder, width=256, blocks=16):
        super().__init__()
        self.width = width
        self.encoder = encoder
        self.conv00 = nn.Conv2d((64 + 2)*4+2, self.width, 1)

        self.conv0 = simple_attn(self.width, blocks)
        self.conv1 = simple_attn(self.width, blocks)
        #self.conv2 = simple_attn(self.width, blocks)
        #self.conv3 = simple_attn(self.width, blocks)
        
        self.fc1 = nn.Conv2d(self.width, 256, 1)
        self.fc2 = nn.Conv2d(256, 3, 1)
    
    @property
    def device(self):
        return next(self.parameters()).device

    def gen_feat(self, inp):
        self.inp = inp
        self.feat = self.encoder(inp)
        return self.feat
        
    def query_rgb(self, coord, cell):      
        feat = (self.feat)
        grid = 0
        pos_lr = make_coord(feat.shape[-2:], flatten=False).to(self.device) \
            .permute(2, 0, 1) \
            .unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])

        # Ensure coord and cell are moved to the same device as the model
        coord = coord.to(self.device)
        cell = cell.to(self.device)

        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2
        vx_lst = [-1, 1]
        vy_lst = [-1, 1]
        eps_shift = 1e-6

        rel_coords = []
        feat_s = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:

                coord_ = coord.clone()
                coord_[:, :, :, 0] += vx * rx + eps_shift
                coord_[:, :, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                feat_ = F.grid_sample(feat, coord_.flip(-1), mode='nearest', align_corners=False)

                old_coord = F.grid_sample(pos_lr, coord_.flip(-1), mode='nearest', align_corners=False)
                rel_coord = coord.permute(0, 3, 1, 2) - old_coord
                rel_coord[:, 0, :, :] *= feat.shape[-2]
                rel_coord[:, 1, :, :] *= feat.shape[-1]

                area = torch.abs(rel_coord[:, 0, :, :] * rel_coord[:, 1, :, :])
                areas.append(area + 1e-9)

                rel_coords.append(rel_coord)
                feat_s.append(feat_)
                
        rel_cell = cell.clone()
        rel_cell[:,0] *= feat.shape[-2]
        rel_cell[:,1] *= feat.shape[-1]

        tot_area = torch.stack(areas).sum(dim=0)
        t = areas[0]; areas[0] = areas[3]; areas[3] = t
        t = areas[1]; areas[1] = areas[2]; areas[2] = t

        for index, area in enumerate(areas):
            feat_s[index] = feat_s[index] * (area / tot_area).unsqueeze(1)

        grid = torch.cat([*rel_coords, *feat_s, \
            rel_cell.unsqueeze(-1).unsqueeze(-1).repeat(1,1,coord.shape[1],coord.shape[2])],dim=1)

        x = self.conv00(grid)
        x = self.conv0(x, 0)
        x = self.conv1(x, 1)

        feat = x
        rec = self.fc2(F.gelu(self.fc1(feat)))

        ret = rec + F.grid_sample(self.inp, coord.flip(-1), mode='bilinear',\
                                padding_mode='border', align_corners=False)
        return rec,ret

    def forward(self, inp, coord, cell):
        self.gen_feat(inp)
        rec, ret = self.query_rgb(coord, cell)
        return rec, ret
    
    def save(self, path, save_encoder=True):
        """
        Saves the model's state dictionary to a file.

        Args:
            path (str): Path to save the .pth file.
            save_encoder (bool): If False, only the SRNO shell parameters are saved,
                                 excluding the encoder. Defaults to True.
        """
        if save_encoder:
            state_dict = self.state_dict()
        else:
            state_dict = {}
            for key, value in self.state_dict().items():
                if not key.startswith('encoder.'):
                    state_dict[key] = value
        
        torch.save(state_dict, path)

    def load(self, path, load_encoder=True):
        """
        Loads the model's state dictionary from a file.

        Args:
            path (str): Path to the .pth file to load.
            load_encoder (bool): If False, skips loading the encoder parameters.
                                 Defaults to True.
        """
        state_dict = torch.load(path, map_location='cpu')
        if "model" in state_dict:
            state_dict = state_dict["model"]["sd"]
        else:
            state_dict = state_dict
        if not load_encoder:
            # Filter out encoder parameters
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith('encoder.')}
        
        self.load_state_dict(state_dict, strict=True)



