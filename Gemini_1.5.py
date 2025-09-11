import torch
import torch.nn as nn
import math

# Define a single attention head for self-attention
class AttentionHead(nn.Module):
    def __init__(self, d_model, head_size):
        super().__init__()
        self.query = nn.Linear(d_model, head_size, bias=False)
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        Q = self.query(x)  # Shape: (batch, seq_len, head_size)
        K = self.key(x)
        V = self.value(x)
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(K.size(-1))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, V)

# Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        head_size = d_model // num_heads
        self.heads = nn.ModuleList([AttentionHead(d_model, head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # Concatenate heads
        out = self.proj(out)
        return self.dropout(out)

# Mixture of Experts (MoE) Layer
class MoELayer(nn.Module):
    def __init__(self, d_model, num_experts, expert_size):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(d_model, expert_size) for _ in range(num_experts)])
        self.gate = nn.Linear(d_model, num_experts)  # Gating network
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # Gating: decide which expert to use for each token
        gate_scores = torch.softmax(self.gate(x), dim=-1)  # (batch, seq_len, num_experts)
        # Compute expert outputs
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)  # (batch, seq_len, expert_size, num_experts)
        # Weighted sum of expert outputs
        out = torch.einsum('bsn,bsen->bse', gate_scores, expert_outputs)
        return self.dropout(out)

# Feed-Forward Network (post-attention)
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return self.dropout(x)

# Transformer Decoder Block
class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, num_experts, expert_size, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.moe = MoELayer(d_model, num_experts, expert_size)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + self.norm1(self.attn(x))  # Self-attention + residual
        x = x + self.norm2(self.moe(x))   # MoE layer + residual
        x = x + self.norm3(self.ff(x))    # Feed-forward + residual
        return x

# Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

# Simplified Transformer Model (Decoder-Only)
class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, num_experts=4, expert_size=512, d_ff=2048):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.decoder_layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, num_experts, expert_size, d_ff)
            for _ in range(num_layers)
        ])
        self.final_layer = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        for layer in self.decoder_layers:
            x = layer(x)
        return self.final_layer(x)

# Example usage
def main():
    # Hyperparameters
    vocab_size = 10000  # Example vocab size (e.g., for a tokenizer)
    batch_size = 32
    seq_len = 50
    d_model = 512

    # Initialize model
    model = SimpleTransformer(vocab_size=vocab_size)
    model.eval()

    # Dummy input (batch of token IDs)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Forward pass
    with torch.no_grad():
        output = model(input_ids)
    print(f"Output shape: {output.shape}")  # Should be (batch_size, seq_len, vocab_size)

if __name__ == "__main__":
    main()
