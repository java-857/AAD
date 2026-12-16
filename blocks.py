import math
import torch
import torch.nn as nn


class CrossAxisFusion(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        self.groups = groups
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(-1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.axis_h_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.axis_w_pool = nn.AdaptiveAvgPool2d((1, None))
        self.group_norm = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.mix_1d = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1, stride=17)
        self.proj_1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)

    def forward(self, feat_a, feat_b):
        b, c, h_a, w = feat_a.size()
        _, _, h_b, _ = feat_b.size()

        ga = feat_a.reshape(b * self.groups, -1, h_a, w)
        gb = feat_b.reshape(b * self.groups, -1, h_b, w)

        ha = self.axis_h_pool(ga)
        wa = self.axis_w_pool(ga).permute(0, 1, 3, 2)

        hb = self.axis_h_pool(gb)
        wb = self.axis_w_pool(gb).permute(0, 1, 3, 2)

        gate_a = self.proj_1x1(torch.cat([ha, wa], dim=2))
        ha, wa = torch.split(gate_a, [h_a, w], dim=2)

        gate_b = self.proj_1x1(torch.cat([hb, wb], dim=2))
        hb, wb = torch.split(gate_b, [h_b, w], dim=2)

        na = self.group_norm(ga * ha.sigmoid() * wa.permute(0, 1, 3, 2).sigmoid())
        nb = self.group_norm(gb * hb.sigmoid() * wb.permute(0, 1, 3, 2).sigmoid())

        qa = self.softmax(self.global_pool(na).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        kb = nb.reshape(b * self.groups, c // self.groups, -1)

        qb = self.softmax(self.global_pool(nb).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        ka = na.reshape(b * self.groups, c // self.groups, -1)

        merged = torch.cat([torch.matmul(qa, kb), torch.matmul(qb, ka)], dim=2)
        weights = self.mix_1d(merged).reshape(b * self.groups, 1, h_b, w)
        return (gb * weights.sigmoid()).reshape(b, c, h_b, w)


class TemporalAttention4D(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_avg = x.mean(dim=2)
        x_max = x.amax(dim=2)
        pooled = self.alpha * x_avg + self.beta * x_max
        summary = pooled.mean(dim=1, keepdim=True)
        weight = self.sigmoid(self.conv(summary)).unsqueeze(2)
        return x + x * weight


class DCTSpatialAttention4D(nn.Module):
    def __init__(self, feature_dim, dct_kernel_size=3):
        super().__init__()
        self.k = dct_kernel_size
        dct_weights = self._build_dct_basis(self.k)
        self.dct_conv = nn.Conv1d(
            feature_dim,
            feature_dim * self.k,
            kernel_size=self.k,
            padding=self.k // 2,
            groups=feature_dim,
            bias=False,
        )
        dct_weights = dct_weights.repeat(feature_dim, 1, 1)
        self.dct_conv.weight = nn.Parameter(dct_weights, requires_grad=False)
        self.compress = nn.Conv1d(feature_dim * self.k, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def _build_dct_basis(self, k):
        basis = torch.empty(k, 1, k)
        for i in range(k):
            scale = 1.0 / math.sqrt(k) if i == 0 else math.sqrt(2.0 / k)
            for j in range(k):
                basis[i, 0, j] = scale * math.cos((j + 0.5) * i * math.pi / k)
        return basis

    def forward(self, x):
        x_mean_t = x.mean(dim=3)
        freq_feat = self.dct_conv(x_mean_t)
        spatial_weight = self.sigmoid(self.compress(freq_feat)).unsqueeze(-1)
        return x + x * spatial_weight
