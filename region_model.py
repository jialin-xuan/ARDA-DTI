"""Drug-conditioned raw-protein-region content prior, independent of the body.

This is only a complementary content branch. The complete original DTI model
is retained by the surrounding pipeline; this class reads no labels, entity
IDs, interaction graph or test-selection state.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class DrugRegionPrior(nn.Module):
    """Capacity-matched global, uniform-region and drug-query readouts.

    region_mask=True means a real, nonempty residue bin. Query attention has
    one query per drug and one score per head/region. latest_attention contains
    detached PRE-dropout weights [B,heads,K], zero on invalid/empty bins.
    Global mode reports zero region weights; uniform mode reports mask means.
    """
    def __init__(self, fp_dim=1024, protein_dim=1280, hidden_dim=128,
                 num_heads=4, dropout=.2, pooling="query", output_gate=False):
        super().__init__()
        if min(fp_dim, protein_dim, hidden_dim, num_heads) < 1:
            raise ValueError("Feature dimensions and num_heads must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if pooling not in {"global", "uniform", "query"}:
            raise ValueError("pooling must be global, uniform or query")
        if not math.isfinite(float(dropout)) or not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0,1)")
        self.fp_dim, self.protein_dim = int(fp_dim), int(protein_dim)
        self.hidden_dim, self.num_heads = int(hidden_dim), int(num_heads)
        self.dropout, self.pooling = float(dropout), pooling
        self.output_gate = bool(output_gate)
        self.head_dim = self.hidden_dim // self.num_heads
        self.drug_encoder = nn.Sequential(nn.LayerNorm(self.fp_dim),
            nn.Linear(self.fp_dim, self.hidden_dim), nn.GELU(), nn.Dropout(self.dropout))
        # The SAME protein encoder is used for global and per-region raw ESM.
        self.protein_encoder = nn.Sequential(nn.LayerNorm(self.protein_dim),
            nn.Linear(self.protein_dim, self.hidden_dim), nn.GELU(), nn.Dropout(self.dropout))
        # Registered in every pooling mode for an explicit capacity control.
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attention_dropout = nn.Dropout(.1)
        self.pair_head = nn.Sequential(nn.Linear(7 * self.hidden_dim, self.hidden_dim),
            nn.GELU(), nn.Dropout(self.dropout), nn.Linear(self.hidden_dim, 32),
            nn.GELU(), nn.Dropout(self.dropout), nn.Linear(32, 2))
        # Construct after all common parameters so equal seeds also initialize
        # all common weights equally with output_gate=False/True.
        if self.output_gate:
            self.head_output_gate = nn.Linear(self.hidden_dim, self.num_heads)
        self.reset_adaptation_parameters()
        self.latest_attention = None

    def reset_adaptation_parameters(self):
        """Restore gate identity after any optional generic initialization."""
        if self.output_gate:
            nn.init.zeros_(self.head_output_gate.weight)
            nn.init.zeros_(self.head_output_gate.bias)

    def _validate(self, fp, global_mean, regions, region_mask):
        if not torch.is_tensor(fp) or fp.ndim != 2 or fp.shape[1] != self.fp_dim:
            raise ValueError(f"fp must have shape [B,{self.fp_dim}]")
        batch = fp.shape[0]
        if batch < 1:
            raise ValueError("A nonempty batch is required")
        if (not torch.is_tensor(global_mean) or global_mean.shape != (batch, self.protein_dim)
                or not global_mean.is_floating_point()):
            raise ValueError(f"global_mean must be floating [B,{self.protein_dim}]")
        if (not torch.is_tensor(regions) or regions.ndim != 3
                or regions.shape[0] != batch or regions.shape[2] != self.protein_dim
                or not regions.is_floating_point()):
            raise ValueError(f"regions must be floating [B,K,{self.protein_dim}]")
        if (not torch.is_tensor(region_mask) or region_mask.dtype != torch.bool
                or region_mask.shape != regions.shape[:2]):
            raise ValueError("region_mask must be bool [B,K], True for valid bins")
        parameter = next(self.parameters())
        if any(value.device != parameter.device for value in (fp, global_mean, regions, region_mask)):
            raise ValueError("All inputs and model must share a device")
        return (fp.to(dtype=parameter.dtype), global_mean.to(dtype=parameter.dtype),
                regions.to(dtype=parameter.dtype), region_mask)

    def _local(self, drug, global_feature, regions, mask):
        batch, bins = mask.shape
        global_local = self.out_proj(self.v_proj(global_feature))
        if self.pooling == "global" or bins == 0:
            self.latest_attention = regions.new_zeros((batch, self.num_heads, bins)).detach()
            return global_local
        # Clear before LayerNorm (also protects against NaN/Inf in padding),
        # and after the shared encoder so invalid input gradients stay zero.
        safe_regions = regions.masked_fill(~mask.unsqueeze(-1), 0.)
        encoded = self.protein_encoder(safe_regions).masked_fill(~mask.unsqueeze(-1), 0.)
        values = self.v_proj(encoded)
        counts = mask.sum(dim=1)
        nonempty = counts > 0
        if self.pooling == "uniform":
            weights = mask.to(values.dtype) / counts.clamp_min(1).unsqueeze(-1)
            self.latest_attention = weights[:, None, :].expand(-1, self.num_heads, -1).detach()
            local = self.out_proj((values * weights.unsqueeze(-1)).sum(dim=1))
        else:
            query = self.q_proj(drug).reshape(batch, self.num_heads, self.head_dim)
            keys = self.k_proj(encoded).reshape(batch, bins, self.num_heads, self.head_dim).transpose(1, 2)
            value_heads = values.reshape(batch, bins, self.num_heads, self.head_dim).transpose(1, 2)
            scores = (keys * query.unsqueeze(-2)).sum(dim=-1) / math.sqrt(self.head_dim)
            safe_mask = mask.clone()
            safe_mask[:, 0] |= ~nonempty  # one numerical dummy, never reported/used
            weights = scores.masked_fill(~safe_mask[:, None, :], -float("inf")).softmax(dim=-1)
            weights = weights * mask[:, None, :]
            self.latest_attention = weights.detach()
            context = (self.attention_dropout(weights).unsqueeze(-1) * value_heads).sum(dim=-2)
            if self.output_gate:
                # Query-dependent per-head gate AFTER attention/value summing
                # and BEFORE head concatenation/out_proj. Zero init gives 1.
                gate = 2. * self.head_output_gate(drug).sigmoid()
                context = context * gate.unsqueeze(-1)
            local = self.out_proj(context.reshape(batch, self.hidden_dim))
        # A truly empty protein bin set always uses the same global fallback,
        # including when a learned query output gate is enabled.
        return torch.where(nonempty.unsqueeze(-1), local, global_local)

    def forward(self, fp, global_mean, regions, region_mask):
        self.latest_attention = None
        fp, global_mean, regions, region_mask = self._validate(fp, global_mean, regions, region_mask)
        drug = self.drug_encoder(fp)
        global_feature = self.protein_encoder(global_mean)
        local = self._local(drug, global_feature, regions, region_mask)
        pair = torch.cat((drug, global_feature, drug * global_feature,
            (drug - global_feature).abs(), local, drug * local, (drug - local).abs()), dim=-1)
        return self.pair_head(pair)
