import torch
import torch.nn as nn


class TripletLoss(nn.Module):
    def __init__(self, margin = 0.5):
        super().__init__()
        self.margin = margin
    def oklid(self, pos_anchor, neg_anchor):
        return (pos_anchor - neg_anchor).pow(2).sum(1).add(1e-8).sqrt()
    
    def forward(self, anchor, pos, neg):
        dist_pos = self.oklid(anchor, pos)
        dist_neg = self.oklid(anchor, neg)
        losses = torch.relu(dist_pos - dist_neg + self.margin)
        hard_triplets = losses[losses > 0]
        if len(hard_triplets) > 0:
            return hard_triplets.mean()
        else:
            return losses.mean()