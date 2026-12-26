import torch
import torch.nn as nn

class SASRec(nn.Module):
    def __init__(self, num_items, max_len=50, hidden_dim=64, num_heads=2, num_layers=2, dropout=0.2):
        super(SASRec, self).__init__()
        self.num_items = num_items
        self.max_len = max_len
        self.hidden_dim = hidden_dim
        
        # Item embeddings (index 0 is reserved for padding)
        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        # Learnable positional embeddings
        self.pos_embedding = nn.Embedding(max_len, hidden_dim)
        self.emb_dropout = nn.Dropout(dropout)
        
        # Transformer Encoder Blocks with Pre-LayerNorm style
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, input_seqs):
        batch_size, seq_len = input_seqs.size()
        
        # Item embeddings + Positional embeddings
        positions = torch.arange(seq_len, dtype=torch.long, device=input_seqs.device).unsqueeze(0).expand(batch_size, -1)
        x = self.item_embedding(input_seqs) + self.pos_embedding(positions)
        x = self.emb_dropout(x)
        
        # Causal mask: prevent attending to future items (autoregressive)
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float('-inf'), device=input_seqs.device), diagonal=1)
        # Padding mask: do not attend to index 0 padding tokens
        padding_mask = (input_seqs == 0)
        
        # Pass through Transformer encoder
        output = self.transformer_encoder(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        output = self.layer_norm(output)
        
        # Return sequence representations
        return output

    def predict(self, seq_rep):
        # Dot-product with all item embeddings (1 to num_items)
        # seq_rep: [batch_size, hidden_dim]
        all_item_weights = self.item_embedding.weight[1:self.num_items + 1] # [num_items, hidden_dim]
        scores = torch.matmul(seq_rep, all_item_weights.t()) # [batch_size, num_items]
        return scores
