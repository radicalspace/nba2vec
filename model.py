"""
model.py -- steps 1-9: factorized spatio-temporal Transformer encoder + SupCon loss.

Input : feats (B, N=11, T, F=16), types (B, N)   [slot 0 = target, slot 1 = ball]
Output: L2-normalised embedding (B, E)  (+ optionally the pre-head pooled vector (B, D))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# entity types: 0 target, 1 ball, 2 teammate, 3 opponent, 4 masked (dropped by augmentation)
N_TYPES = 5


class FactorizedBlock(nn.Module):
    """Pre-LN block: temporal attention (per entity) -> spatial attention (per frame) -> MLP."""

    def __init__(self, d, heads=4, p=0.1):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.t_attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.s_attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))

    def forward(self, x):                                   # x: (B, N, T, D)
        B, N, T, D = x.shape
        h = self.n1(x).reshape(B * N, T, D)                 # step 4a: each entity over its own T frames
        h, _ = self.t_attn(h, h, h, need_weights=False)
        x = x + h.reshape(B, N, T, D)

        h = self.n2(x).permute(0, 2, 1, 3).reshape(B * T, N, D)   # step 4b: entities within a frame
        h, _ = self.s_attn(h, h, h, need_weights=False)
        x = x + h.reshape(B, T, N, D).permute(0, 2, 1, 3)

        return x + self.mlp(self.n3(x))                     # step 4c


class PlayerEncoder(nn.Module):
    def __init__(self, in_feats=16, T=64, d=128, emb=128, depth=4, heads=4, p=0.1, n_aux=0):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_feats, d), nn.LayerNorm(d))      # step 1
        self.type_emb = nn.Embedding(N_TYPES, d)                                   # step 2
        self.pos_emb = nn.Parameter(torch.randn(1, 1, T, d) * 0.02)                # step 3
        self.blocks = nn.ModuleList(FactorizedBlock(d, heads, p) for _ in range(depth))  # step 4
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)                    # step 6
        self.pool_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, emb))  # step 7
        if n_aux>0:
            self.aux = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_aux))
        else:
            self.aux = None

    def forward(self, feats, types, off=None, return_pooled=False,return_aux=True):
        x = self.in_proj(feats)
        x = x + self.type_emb(types)[:, :, None, :] + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        tgt = x[:, 0]                                       # step 5: target is always slot 0 -> (B, T, D)
        q = self.pool_q.expand(tgt.size(0), -1, -1)
        pooled, _ = self.pool_attn(q, tgt, tgt, need_weights=False)
        pooled = pooled.squeeze(1)                          # (B, D)
        z = F.normalize(self.head(pooled).float(), dim=-1)  # step 8
        out = [z]
        if return_pooled:
            out.append(pooled)
        if return_aux:
            out.append(self.aux(pooled) if self.aux is not None else None)
        return out[0] if len(out) == 1 else tuple(out)


def supcon_loss(z, labels, temperature=0.1):
    """Step 9. Supervised contrastive loss; positives = same label (excluding self)."""
    z = z.float()
    sim = z @ z.T / temperature
    n = z.size(0)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_pos = (log_prob * pos).sum(1) / pos.sum(1).clamp(min=1)
    return -mean_pos[pos.any(1)].mean()
