#!/usr/bin/env python3
"""
fusion_model.py

Multimodal fusion model combining:
- Video frames (via CLIP ViT encoder)
- Telemetry (Transformer or MLP)
- [Optional] Notes (text embedding via CLIP text encoder)
Outputs: fused embedding (512-D)
"""

import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel

class TelemetryEncoder(nn.Module):
    """Encodes telemetry sequence (T,7) → 512-D embedding."""
    def __init__(self, input_dim=7, hidden_dim=128, n_layers=2, embed_dim=512):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim*2,
            dropout=0.1, batch_first=True)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_dim, embed_dim)

    def forward(self, telemetry):
        # telemetry: (B,T,7)
        x = self.input_proj(telemetry)          # (B,T,hidden)
        x = self.transformer(x)                 # (B,T,hidden)
        x = x.mean(dim=1)                       # temporal mean pool
        return self.fc(x)                       # (B,embed_dim)


class MultimodalFusionModel(nn.Module):
    def __init__(self, device="cuda", embed_dim=512, video_backbone="openai/clip-vit-base-patch16"):
        super().__init__()
        # Load pretrained CLIP
        self.clip = CLIPModel.from_pretrained(video_backbone)
        self.clip_processor = CLIPProcessor.from_pretrained(video_backbone)
        self.video_proj = nn.Linear(self.clip.config.projection_dim, embed_dim)
        self.text_proj = nn.Linear(self.clip.config.projection_dim, embed_dim)
        self.telemetry_encoder = TelemetryEncoder(embed_dim=embed_dim)
        self.fusion_fc = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.device = device
        self.embed_dim = embed_dim

    def encode_video(self, frames):
        """
        frames: (B,T,3,H,W)
        Average frame-level CLIP embeddings.
        """
        B,T,C,H,W = frames.shape
        frames = frames.view(B*T, C, H, W)
        with torch.no_grad():
            vision_embeds = self.clip.get_image_features(frames)  # (B*T, clip_dim)
        vision_embeds = vision_embeds.view(B, T, -1).mean(dim=1)
        return self.video_proj(vision_embeds)  # (B,embed_dim)

    def encode_text(self, texts):
        with torch.no_grad():
            text_embeds = self.clip.get_text_features(texts)
        return self.text_proj(text_embeds)  # (B,embed_dim)

    def encode_telemetry(self, telemetry):
        return self.telemetry_encoder(telemetry)

    def fuse(self, video_embeds, telemetry_embeds):
        concat = torch.cat([video_embeds, telemetry_embeds], dim=-1)
        return self.fusion_fc(concat)

    def forward(self, frames, telemetry, texts=None):
        video_embeds = self.encode_video(frames)
        telemetry_embeds = self.encode_telemetry(telemetry)
        fused_embeds = self.fuse(video_embeds, telemetry_embeds)
        fused_embeds = nn.functional.normalize(fused_embeds, dim=-1)
        text_embeds = None
        if texts is not None:
            text_embeds = self.encode_text(texts)
            text_embeds = nn.functional.normalize(text_embeds, dim=-1)
        return fused_embeds, text_embeds
