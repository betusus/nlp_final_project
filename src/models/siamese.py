import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseNetwork(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, anchor_ids, positive_ids, negative_ids):
        anchor_emb = self.encoder(anchor_ids)
        positive_emb = self.encoder(positive_ids)
        negative_emb = self.encoder(negative_ids)
        return anchor_emb, positive_emb, negative_emb