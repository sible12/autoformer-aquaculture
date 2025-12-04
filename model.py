# model.py
import torch
import torch.nn as nn
from layers.Embed import DataEmbedding
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer

class AutoformerClassifier(nn.Module):
    def __init__(self, input_dim, d_model, num_classes, e_layers=2, dropout=0.1):
        super().__init__()
        self.enc_embedding = DataEmbedding(c_in=input_dim, d_model=d_model, embed_type='fixed', freq='h', dropout=dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(FullAttention(False, attention_dropout=dropout), d_model, 4),
                    d_model,
                    d_ff=d_model*4,
                    dropout=dropout,
                    activation="gelu"
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x, x_mark):
        enc_out = self.enc_embedding(x, x_mark)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        out = enc_out.permute(0, 2, 1)
        out = self.pool(out).squeeze(-1)
        logits = self.fc(out)
        return logits

