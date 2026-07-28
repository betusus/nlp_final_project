import torch
import torch.nn as nn
import torch.nn.functional as F

class StyleEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, output_dim):
        super().__init__()
        
        self.embedding = nn.Embedding(num_embeddings=vocab_size , embedding_dim=embed_dim)
        self.conv3 = nn.Conv1d(embed_dim, 128,3)
        self.conv5 = nn.Conv1d(embed_dim, 128,5)
        self.conv7= nn.Conv1d(embed_dim, 128,7)
        self.dropout = nn.Dropout(p=0.3)
        self.linear = nn.Linear(384, output_dim)
    
    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = x.transpose(1,2)
        x3 = F.relu(self.conv3(x))
        x5 = F.relu(self.conv5(x))
        x7 = F.relu(self.conv7(x))

        x3 = torch.max(x3,dim=2)[0]
        x5 = torch.max(x5,dim=2)[0]
        x7 = torch.max(x7,dim=2)[0]

        x = torch.cat([x3,x5,x7],dim=1)
        x = self.dropout(x)
        x = self.linear(x)
        x = F.normalize(x, p=2, dim=1)
        return x
