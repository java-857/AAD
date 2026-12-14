import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from blocks import CrossAxisFusion, TemporalAttention4D, DCTSpatialAttention4D


class ChannelProjection(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        if c_in > c_out:
            self.conv1x1 = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        if self.c_in > self.c_out:
            return self.conv1x1(x)
        if self.c_in < self.c_out:
            return F.pad(x, [0, 0, 0, 0, 0, self.c_out - self.c_in, 0, 0])
        return x


class LayerWeightNorm(object):
    def apply(self, model):
        last_weight = None
        for _, module in list(model.named_children()):
            if hasattr(module, "weight") and (
                not module.__class__.__name__.startswith("BatchNorm")
            ):
                if module.weight is None or module.weight.data.ndim < 2:
                    continue
                module.weight.data = torch.renorm(module.weight.data, 2, 0, maxnorm=2)
                last_weight = module.weight
        if last_weight is not None and last_weight.data.ndim >= 2:
            last_weight.data = torch.renorm(last_weight.data, 2, 0, maxnorm=0.5)


class MultiScaleTemporalConv(nn.Module):
    def __init__(self, cin, cout, dilation_factor=1):
        super().__init__()
        self.branches = nn.ModuleList()
        self.kernel_set = [1, 2, 3, 5]
        branch_out = int(cout / len(self.kernel_set))
        for k in self.kernel_set:
            self.branches.append(nn.Conv2d(cin, branch_out, (1, k), dilation=(1, dilation_factor)))

    def forward(self, x):
        outs = [branch(x) for branch in self.branches]
        min_len = outs[-1].size(3)
        outs = [o[..., -min_len:] for o in outs]
        return torch.cat(outs, dim=1)


class DynamicCrossAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        bias_scale: float = 1.0,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.bias_scale = float(bias_scale)

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn_drop = nn.Dropout(float(dropout))

    def _split_heads(self, x: torch.Tensor, bsz: int, seqlen: int) -> torch.Tensor:
        return x.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        time_bias: Optional[torch.Tensor] = None,
        head_bias: Optional[torch.Tensor] = None,
    ):
        bsz, tgt_len, _ = query.shape
        _, src_len, _ = key.shape

        q = self._split_heads(self.q_proj(query), bsz, tgt_len)
        k = self._split_heads(self.k_proj(key), bsz, src_len)
        v = self._split_heads(self.v_proj(value), bsz, src_len)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if time_bias is not None and head_bias is not None:
            attn_logits = attn_logits + self.bias_scale * (time_bias + head_bias)

        attn_weights = self.attn_drop(torch.softmax(attn_logits, dim=-1))
        attn = torch.matmul(attn_weights, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, tgt_len, self.embed_dim)
        return self.out_proj(attn)


class MyNet(nn.Module):
    def __init__(
        self,
        chans=64,
        samples=256,
        num_classes=2,
        kernel=8,
        depth=16,
        lm_hidden_size=768,
        embedding_dim=128,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.chan_mix = nn.Parameter(torch.randn(depth, depth).float(), requires_grad=True)
        self.chan_proj = ChannelProjection(chans, depth)

        self.temp_encoder = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=depth, kernel_size=(1, 1), groups=1, bias=False),
            nn.BatchNorm2d(depth),
            nn.Conv2d(in_channels=depth, out_channels=depth, kernel_size=(1, kernel), groups=depth, bias=False),
            nn.BatchNorm2d(depth),
            nn.GELU(),
        )

        self.spat_encoder = nn.Sequential(
            nn.Conv2d(depth, depth, kernel_size=(1, 1), groups=1, bias=False),
            nn.BatchNorm2d(depth),
            nn.Conv2d(depth, depth, kernel_size=(chans, 1), groups=depth, bias=False),
            nn.BatchNorm2d(depth),
            nn.GELU(),
        )

        self.ms_branch = MultiScaleTemporalConv(depth, depth, dilation_factor=1)
        self.ms_norm = nn.BatchNorm2d(depth)
        self.dropout = 0.65

        self.st_fusion = CrossAxisFusion(depth, depth // 2)
        self.temp_attn = TemporalAttention4D(kernel_size=3)
        self.spat_attn = DCTSpatialAttention4D(depth, dct_kernel_size=3)
        self.temp_gate = nn.Parameter(torch.tensor(-1.0))
        self.spat_gate = nn.Parameter(torch.tensor(-1.0))

        self.cross_num_heads = 4
        self.time_bias_net = nn.Sequential(
            nn.Conv2d(depth, 1, kernel_size=1, bias=True)
        )
        self.head_bias_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(depth, self.cross_num_heads, bias=True),
        )

        self.eeg_token_proj = nn.Linear(depth, embedding_dim)
        self.text_proj = nn.Linear(lm_hidden_size, embedding_dim)
        self.cross_attn = DynamicCrossAttention(
            embed_dim=embedding_dim,
            num_heads=self.cross_num_heads,
            dropout=0.1,
        )
        self.attn_norm = nn.LayerNorm(embedding_dim)

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, text_embed, return_clip_features: bool = False):
        base_feat = self.temp_encoder(x)

        t_enhanced = self.temp_attn(base_feat)
        t_gate = torch.sigmoid(self.temp_gate)
        temp_feat = base_feat + t_gate * (t_enhanced - base_feat)

        s_enhanced = self.spat_attn(base_feat)
        s_gate = torch.sigmoid(self.spat_gate)
        spat_feat = self.spat_encoder(base_feat + s_gate * (s_enhanced - base_feat))

        ms_feat = self.ms_branch(base_feat)
        ms_drop = F.dropout(ms_feat, self.dropout, training=self.training)
        ms_aligned = F.interpolate(ms_drop, size=(temp_feat.size(2), temp_feat.size(3)), mode='bilinear', align_corners=False)
        temp_feat = self.ms_norm(ms_aligned + temp_feat)

        temp_feat = self.chan_proj(temp_feat.permute(0, 2, 1, 3))
        mixed_temp = torch.einsum('bdcw,sc->bdsw', temp_feat, self.chan_mix)

        fused_st = self.st_fusion(mixed_temp, spat_feat)

        eeg_tokens = fused_st.squeeze(2).transpose(1, 2)
        eeg_tokens = F.normalize(self.eeg_token_proj(eeg_tokens), p=2, dim=-1)

        if text_embed.dim() == 2:
            text_embed = text_embed.unsqueeze(1)
        text_embed = F.normalize(self.text_proj(text_embed), p=2, dim=-1)

        eeg_global = F.normalize(eeg_tokens.mean(dim=1), p=2, dim=-1)
        text_global = F.normalize(text_embed.mean(dim=1), p=2, dim=-1)

        time_map = self.time_bias_net(spat_feat).squeeze(2).squeeze(1)
        time_bias = torch.softmax(time_map, dim=-1).unsqueeze(1).unsqueeze(-1)
        head_logits = self.head_bias_net(mixed_temp)
        head_bias = torch.softmax(head_logits, dim=-1).unsqueeze(-1).unsqueeze(-1)

        attn_out = self.cross_attn(
            eeg_tokens,
            text_embed,
            text_embed,
            time_bias=time_bias,
            head_bias=head_bias,
        )
        fused_tokens = self.attn_norm(eeg_tokens + attn_out)
        pooled = fused_tokens.mean(dim=1)
        logits = self.classifier(pooled)

        if return_clip_features:
            return logits, eeg_global, text_global
        return logits
