import torch
import torch.nn as nn
import torch.nn.functional as F
#--------------------------------------------

# DENENMEDİ HENÜZ!!!!!

#------------------------------------------------

class StyleEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, output_dim, num_filters=64, lstm_hidden=64):
        super().__init__()
        
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim)
        
        self.conv3 = nn.Conv1d(embed_dim, num_filters, 3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, num_filters, 5, padding=2)
        self.conv7 = nn.Conv1d(embed_dim, num_filters, 7, padding=3)
        
        self.bn = nn.BatchNorm1d(num_filters * 3)
        

        self.lstm = nn.LSTM(input_size=num_filters * 3, 
                            hidden_size=lstm_hidden, 
                            num_layers=1, 
                            batch_first=True, 
                            bidirectional=True)
        
        self.dropout = nn.Dropout(p=0.4)
        
        self.linear = nn.Linear(lstm_hidden * 2, output_dim)
    
    def forward(self, input_ids):
        x = self.embedding(input_ids).transpose(1, 2)
        
        x3 = F.relu(self.conv3(x))
        x5 = F.relu(self.conv5(x))
        x7 = F.relu(self.conv7(x))
        
        combined = torch.cat([x3, x5, x7], dim=1)
        
        combined = self.bn(combined)
        combined = combined.permute(0, 2, 1) 
        
        lstm_out, _ = self.lstm(combined)
        x = torch.max(lstm_out, dim=1)[0]
        
        x = self.dropout(x)
        x = self.linear(x)
        
        x = F.normalize(x, p=2, dim=1)
        
        return x