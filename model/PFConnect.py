import torch
import torch.nn as nn
import torch.nn.functional as F


class linear_layer(nn.Module):
    #
    def __init__(self, input_dim=2048, embed_dim=512):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.proj(x)
        return x


def resize(input,
           size=None,
           scale_factor=None,
           mode='nearest',
           align_corners=None):

    if isinstance(size, torch.Size):
        size = tuple(int(x) for x in size)
    return F.interpolate(input, size, scale_factor, mode, align_corners)


class PFConnect(nn.Module):
    def __init__(self, inter_channels, embedding_dim, output_dim, scale_factor=2):
        super().__init__()
        
        self.level_projections = nn.ModuleList(
          linear_layer(input_dim=channel, embed_dim=embedding_dim)
          for channel in inter_channels
        )
        self.scale_factor = scale_factor
        self.output_proj = nn.Conv1d(
            len(inter_channels) * embedding_dim, output_dim, kernel_size=1
        )

        self.linear1 = nn.Conv1d(embedding_dim, embedding_dim, kernel_size=1)

    @staticmethod   
    def _align_to_input_timestamps(features, stride, target_length):
        # features: (B, E, T_level); formula maps τ to t = floor(s/2) + τ*s.
        offset = stride // 2
        t = torch.arange(target_length, device=features.device, dtype=torch.float32)
        tau = (t - offset) / stride

        lower_float = tau.floor()
        lower = lower_float.long().clamp(0, features.size(-1) - 1)
        upper = (lower + 1).clamp(0, features.size(-1) - 1)
        weight = (tau - lower_float).to(features.dtype)

        aligned = (
            features[:, :, lower] * (1 - weight)[None, None, :]
            + features[:, :, upper] * weight[None, None, :]
        )
        valid = ((tau >= 0) & (tau <= features.size(-1) - 1))
        return aligned * valid[None, None, :]
    
    def forward(self, x):
      
        target_length = x[0].size(-1)
      
        projected = [
          projection(level).transpose(1, 2)
          for projection, level in zip(self.level_projections, x)
        ]
        
        aligned = [
          self._align_to_input_timestamps(
                level, self.scale_factor ** i, target_length
            )
            for i, level in enumerate(projected)
        ]
        
        # f1, f2, f3, f4 = x
        
        # # 各尺度上采样
        # _f4 = self.linear_f4(f4).permute(0,2,1)
        # _f4 = resize(_f4, size=f1.size()[2:],mode='linear',align_corners=False)

        # _f3 = self.linear_f3(f3).permute(0,2,1)
        # _f3 = resize(_f3, size=f1.size()[2:],mode='linear',align_corners=False)

        # _f2 = self.linear_f2(f2).permute(0,2,1)
        # _f2 = resize(_f2, size=f1.size()[2:],mode='linear',align_corners=False)

        # _f1 = self.linear_f1(f1).permute(0,2,1)
        # _f1 = resize(_f1, size=f1.size()[2:],mode='linear',align_corners=False)

        # 融入全局信息
        global_weight = self.linear1(aligned[-1])
        weighted_levels = [aligned[-1]] + [
          level + global_weight for level in reversed(aligned[:-1])
        ]
        
        concat_feature=torch.cat(weighted_levels, dim=1)


        return self.output_proj(concat_feature)