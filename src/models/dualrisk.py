"""DualRisk model faithfully implementing Equations (2)-(32) of Wang et al. (IEEE TITS 2024)."""

import math
from typing import Dict, Tuple
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding across L time steps (Eqs. 3-4)."""

    def __init__(self, seq_len: int, hidden_dim: int):
        super().__init__()
        pe = torch.zeros(seq_len, hidden_dim)
        position = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.pow(
            10000.0,
            torch.arange(0, hidden_dim, 2, dtype=torch.float32) / float(hidden_dim),
        )
        pe[:, 0::2] = torch.sin(position / div_term)
        pe[:, 1::2] = torch.cos(position / div_term)
        # Shape: (1, L, 1, H_e)
        self.register_buffer("pe", pe.unsqueeze(0).unsqueeze(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe


class DynamicSpatiotemporalEncoding(nn.Module):
    """DSTE sub-layer combining Temporal Attention, Static GCN, Spatial Attention, and Gated Fusion (Eqs. 8-17)."""

    def __init__(self, hidden_dim: int, num_heads: int, adj_norm: torch.Tensor):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # 8-head Temporal Attention across L time steps (Eqs. 8-10 + Sec V-D)
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )

        # Static GCN branch with sigmoid activation (Eq. 12)
        self.register_buffer("adj_norm", adj_norm)
        self.gcn_linear = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # 8-head Dynamic Spatial Attention across N_v regions (Eqs. 13-15 + Sec V-D)
        self.spatial_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )

        # Gated Spatial Fusion: eta = sigmoid(E_tem^T W_out + b_out) (Eqs. 16-17)
        self.gate_linear = nn.Linear(hidden_dim, 1, bias=True)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        """
        Args:
            e: Tensor of shape (B, L, N_v, H_e).
        Returns:
            e_out: Tensor of shape (B, L, N_v, H_e).
        """
        bsz, seq_len, n_v, h_e = e.shape

        # 1. Temporal Attention (Eqs. 8-10)
        # Reshape to (B * N_v, L, H_e)
        e_temp_in = e.permute(0, 2, 1, 3).reshape(bsz * n_v, seq_len, h_e)
        e_tem_flat, _ = self.temporal_attn(e_temp_in, e_temp_in, e_temp_in, need_weights=False)
        e_tem = e_tem_flat.reshape(bsz, n_v, seq_len, h_e).permute(0, 2, 1, 3)  # (B, L, N_v, H_e)

        # 2. Static Graph Convolution (Eq. 12)
        # A_hat_norm @ E_tem @ W_gcn
        e_gcn_proj = self.gcn_linear(e_tem)  # (B, L, N_v, H_e)
        e_s = torch.sigmoid(torch.einsum("ij,bljh->blih", self.adj_norm, e_gcn_proj))

        # 3. Dynamic Spatial Attention (Eqs. 13-15)
        # Q, K from E_tem; V from E (matching Eqs. 13-14)
        q_sp = e_tem.reshape(bsz * seq_len, n_v, h_e)
        v_sp = e.reshape(bsz * seq_len, n_v, h_e)
        e_d_flat, _ = self.spatial_attn(q_sp, q_sp, v_sp, need_weights=False)
        e_d = e_d_flat.reshape(bsz, seq_len, n_v, h_e)

        # 4. Gated Spatial Fusion (Eqs. 16-17)
        eta = torch.sigmoid(self.gate_linear(e_tem))  # (B, L, N_v, 1)
        e_out = eta * e_s + (1.0 - eta) * e_d
        return e_out


class EncoderBlock(nn.Module):
    """Single Transformer-like spatiotemporal encoder block (Eqs. 5-7)."""

    def __init__(self, hidden_dim: int, num_heads: int, adj_norm: torch.Tensor):
        super().__init__()
        self.dste = DynamicSpatiotemporalEncoding(hidden_dim, num_heads, adj_norm)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.ReLU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        e_mid = self.norm1(e + self.dste(e))
        e_next = self.norm2(e_mid + self.ffn(e_mid))
        return e_next


class TwoLayerHead(nn.Module):
    """2-layer MLP head used in Probability and Severity branches (Eqs. 26-29)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


class DualRisk(nn.Module):
    """
    DualRisk: Two-Branch Model for Sparse Traffic Accident Risk Forecasting.
    Matches Eqs. (2)-(32) of Wang et al., IEEE TITS, Vol. 25, No. 12, Dec 2024.
    """

    def __init__(
        self,
        num_nodes: int,
        in_features: int = 10,
        seq_len: int = 12,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        num_heads: int = 8,
        adj_norm: torch.Tensor = None,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_features = in_features
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        if adj_norm is None:
            adj_norm = torch.eye(num_nodes, dtype=torch.float32)

        # 1. Input Embedding + Positional Encoding (Eqs. 2-4)
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.pos_enc = PositionalEncoding(seq_len, hidden_dim)

        # 2. Stacked Encoder Blocks (Eqs. 5-17)
        self.blocks = nn.ModuleList(
            [EncoderBlock(hidden_dim, num_heads, adj_norm) for _ in range(num_blocks)]
        )

        # 3. Temporal Readout (Eqs. 18-20)
        self.w_fuse = nn.Linear(hidden_dim, 1, bias=False)

        # 4. STID Identity Attaching (Eqs. 21-23)
        self.emb_time = nn.Embedding(24, hidden_dim)
        self.emb_day = nn.Embedding(7, hidden_dim)
        self.emb_region = nn.Parameter(torch.randn(num_nodes, hidden_dim) * 0.02)
        self.w_id = nn.Linear(4 * hidden_dim, hidden_dim)

        # 5. Two-Branch Predicting Module (Eqs. 26-29)
        self.mlp_pi = TwoLayerHead(hidden_dim)
        self.mlp_n = TwoLayerHead(hidden_dim)
        self.mlp_p = TwoLayerHead(hidden_dim)
        self.mlp_s = TwoLayerHead(hidden_dim)

    def encode(
        self, x: torch.Tensor, tod: torch.Tensor, dow: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode historical traffic dynamics into spatiotemporal embedding E^{st}.

        Args:
            x: Input features of shape (B, L, N_v, H_f).
            tod: Target time-of-day indices (0..23) of shape (B,).
            dow: Target day-of-week indices (0..6) of shape (B,).
        Returns:
            e_st: Spatiotemporal embedding of shape (B, N_v, H_e).
        """
        bsz = x.shape[0]
        e = self.pos_enc(self.input_proj(x))  # (B, L, N_v, H_e)
        for block in self.blocks:
            e = block(e)

        # Temporal Readout (Eqs. 18-20)
        w_tilde = torch.relu(self.w_fuse(e)).squeeze(-1)  # (B, L, N_v)
        w = torch.softmax(w_tilde, dim=1)  # (B, L, N_v)
        e_tilde = torch.sum(w.unsqueeze(-1) * e, dim=1)  # (B, N_v, H_e)

        # STID Identity Attaching (Eqs. 21-23)
        e_time = self.emb_time(tod).unsqueeze(1).expand(bsz, self.num_nodes, self.hidden_dim)
        e_day = self.emb_day(dow).unsqueeze(1).expand(bsz, self.num_nodes, self.hidden_dim)
        e_reg = self.emb_region.unsqueeze(0).expand(bsz, self.num_nodes, self.hidden_dim)

        e_cat = torch.cat([e_tilde, e_time, e_day, e_reg], dim=-1)  # (B, N_v, 4*H_e)
        e_st = self.w_id(e_cat)  # (B, N_v, H_e)
        return e_st

    def forward(
        self, x: torch.Tensor, tod: torch.Tensor, dow: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning ZINB parameters, severity, and expected risk (Eqs. 26-32).
        """
        e_st = self.encode(x, tod, dow)

        # Raw paper activations (Eqs. 26-29)
        pi_raw = torch.sigmoid(self.mlp_pi(e_st))
        n_raw = torch.relu(self.mlp_n(e_st))
        p_raw = torch.relu(self.mlp_p(e_st))
        s_raw = torch.sigmoid(self.mlp_s(e_st))

        # Minimal numerical safety clamps (Phase 1 baseline: prevent NaN/0-div)
        pi = torch.clamp(pi_raw, 1e-6, 1.0 - 1e-6)
        n = torch.clamp(n_raw, min=1e-6)
        p = torch.clamp(p_raw, 1e-6, 1.0 - 1e-6)
        s = torch.clamp(s_raw, 1e-4, 1.0 - 1e-4)

        # Expected occurrence c_hat and expected risk y_hat (Eqs. 31-32)
        c_hat = (1.0 - pi) * (n * (1.0 - p) / p)
        y_hat = c_hat * s

        return {
            "pi": pi,
            "n": n,
            "p": p,
            "s": s,
            "c_hat": c_hat,
            "y_hat": y_hat,
            "n_raw": n_raw,
            "p_raw": p_raw,
        }

