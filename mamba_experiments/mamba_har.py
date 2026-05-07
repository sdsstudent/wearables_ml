"""
Mamba HAR model — sequence-to-sequence architecture for CAPTURE-24.

Input:  (batch, seq_len, 3, 300) — sequence of 10s windows at 30 Hz
Output: (batch, seq_len, num_classes) — per-position class logits

Architecture:
    per-window harnet10 encoder (frozen, output 1024-dim) → window embedding
    project 1024 → d_model (128 default)
    N Mamba layers over sequence of embeddings
    Linear head per position

Encoder note: harnet10's feature_extractor outputs (B, 1024, 1) on
(B, 3, 300) input. Stripped via torch.hub.load → model.feature_extractor.

Mamba availability: if mamba-ssm not installed, falls back to Transformer
encoder layer (for scaffold testing). Production use requires mamba-ssm.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from mamba_ssm.modules.mamba_simple import Mamba  # noqa: F401
    HAS_MAMBA = True
except ImportError:
    Mamba = None
    HAS_MAMBA = False


def load_harnet10_encoder():
    """Load harnet10, return just the feature_extractor (encoder), frozen by default."""
    model = torch.hub.load(
        'OxWearables/ssl-wearables', 'harnet10',
        class_num=4, pretrained=True, trust_repo=True,
    )
    encoder = model.feature_extractor
    return encoder


class WindowEncoder(nn.Module):
    """Per-window encoder wrapping harnet10 feature_extractor + projection.

    Projection output is layer-normalised before being fed to the sequence
    block. Without this, the Mamba selective-scan hits numerical overflow
    on the very first batch (randomly-initialised projection produces
    large activations that drive exp() in Mamba's state transitions to NaN).
    """

    def __init__(self, d_model: int = 128, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = load_harnet10_encoder()
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(1024, d_model)
        self.norm = nn.LayerNorm(d_model)

    def train(self, mode: bool = True):
        """Keep frozen encoder in eval() mode so its BatchNorm uses pretrained
        running statistics rather than unstable batch statistics. Without this
        override, training with small batches makes BN emit NaN-producing
        activations that cascade through Mamba's selective scan."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x):
        h = self.encoder(x)         # (B, 1024, 1)
        h = h.squeeze(-1)           # (B, 1024)
        h = self.proj(h)            # (B, d_model)
        h = self.norm(h)
        return h


class MambaHAR(nn.Module):
    """Mamba-over-window-sequences HAR model.

    Args:
        num_classes: output classes
        d_model:     Mamba hidden dim (128 default)
        d_state:     Mamba state dim (16 default per Gu & Dao)
        n_layers:    number of Mamba blocks stacked
        freeze_encoder: freeze harnet10 encoder (True = faster training)
    """

    def __init__(
        self,
        num_classes: int = 4,
        d_model: int = 128,
        d_state: int = 16,
        n_layers: int = 4,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = WindowEncoder(d_model=d_model, freeze_encoder=freeze_encoder)

        if HAS_MAMBA:
            self.sequence_blocks = nn.ModuleList([
                Mamba(d_model=d_model, d_state=d_state)
                for _ in range(n_layers)
            ])
            self.block_kind = 'mamba'
        else:
            # Fallback: Transformer encoder for scaffold testing
            self.sequence_blocks = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=4, dim_feedforward=4 * d_model,
                    batch_first=True, norm_first=True,
                )
                for _ in range(n_layers)
            ])
            self.block_kind = 'transformer_fallback'

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        """
        x: (B, S, 3, 300)
        returns: (B, S, num_classes)

        The harnet10 encoder runs under whatever autocast context the caller
        provides (typically bf16). The Mamba/Transformer sequence blocks are
        forced to fp32 — Mamba's selective-scan underflows/overflows in bf16
        after a few updates, producing the NaN-at-epoch-2 we observed.
        """
        B, S, C, T = x.shape
        x_flat = x.reshape(B * S, C, T)
        embs = self.encoder(x_flat)    # (B*S, d_model), caller-autocast dtype
        embs = embs.view(B, S, -1)     # (B, S, d_model)

        # Force fp32 for the sequence block + head. torch.amp.autocast(enabled=False)
        # disables any outer autocast for the enclosed region.
        with torch.amp.autocast('cuda', enabled=False):
            h = embs.float()
            for block in self.sequence_blocks:
                h = block(h)
            h = self.norm(h)
            logits = self.head(h)      # (B, S, num_classes), fp32
        return logits


if __name__ == '__main__':
    import sys
    print(f'mamba-ssm available: {HAS_MAMBA}')
    print(f'torch: {torch.__version__}, cuda: {torch.cuda.is_available()}')

    model = MambaHAR(num_classes=4, d_model=128, n_layers=4)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'Model kind: {model.block_kind}')
    print(f'Total params: {n_total:,}  Trainable (non-frozen): {n_trainable:,}')

    x = torch.randn(2, 60, 3, 300)
    print(f'\nInput  : {tuple(x.shape)}')

    with torch.no_grad():
        logits = model(x)
    print(f'Logits : {tuple(logits.shape)}')
    assert logits.shape == (2, 60, 4), f'unexpected logits shape {tuple(logits.shape)}'
    print('OK')
