# models/transformer_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ImprovedTransformer(nn.Module):
    """
    复现论文中的改进Transformer模型
    对应论文Section 3: Improved Transformer Model
    主要改进：独立变量token嵌入，稀疏自注意力机制
    """

    def __init__(self, input_dim, d_model=64, nhead=8, num_layers=3,
                 dim_feedforward=256, dropout=0.1, seq_len=24, num_variables=6):
        super(ImprovedTransformer, self).__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.seq_len = seq_len
        self.num_variables = num_variables

        # 1. 独立变量嵌入（论文关键改进）
        # 每个变量有独立的嵌入层
        self.variable_embeddings = nn.ModuleList([
            nn.Linear(1, d_model) for _ in range(num_variables)
        ])

        # 2. 位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout, max_len=seq_len)

        # 3. 稀疏自注意力Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 4. 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(d_model * seq_len, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # 5. 稀疏注意力掩码（可选）
        self.register_buffer('sparse_attention_mask', self._create_sparse_mask())

    def _create_sparse_mask(self):
        """
        创建稀疏注意力掩码
        允许每个时间步只关注最近的几个时间步
        """
        mask = torch.ones(self.seq_len, self.seq_len)
        window_size = self.seq_len // 4  # 只关注最近25%的时间步

        for i in range(self.seq_len):
            start = max(0, i - window_size // 2)
            end = min(self.seq_len, i + window_size // 2 + 1)
            mask[i, start:end] = 0

        return mask.bool()

    def forward(self, x):
        """
        x shape: (batch_size, seq_len, num_variables)
        对应论文Figure 3
        """
        batch_size, seq_len, num_vars = x.shape

        # 1. 独立变量嵌入（论文关键改进点）
        embedded_list = []
        for var_idx in range(num_vars):
            # 提取单个变量
            var_data = x[:, :, var_idx:var_idx + 1]  # (batch, seq, 1)
            # 通过对应的嵌入层
            var_embedded = self.variable_embeddings[var_idx](var_data)  # (batch, seq, d_model)
            embedded_list.append(var_embedded)

        # 组合所有变量的嵌入
        embedded = torch.stack(embedded_list, dim=2)  # (batch, seq, num_vars, d_model)
        # 重塑为(batch, seq*num_vars, d_model)
        embedded = embedded.reshape(batch_size, seq_len * num_vars, self.d_model)

        # 2. 添加位置编码
        embedded = self.positional_encoding(embedded)

        # 3. Transformer编码（使用稀疏注意力掩码）
        if self.sparse_attention_mask is not None:
            # 扩展掩码以匹配多头注意力
            mask = self.sparse_attention_mask[:seq_len * num_vars, :seq_len * num_vars]
            encoded = self.transformer_encoder(embedded, mask=mask)
        else:
            encoded = self.transformer_encoder(embedded)

        # 4. 展平并输出
        encoded_flat = encoded.reshape(batch_size, -1)
        output = self.output_layer(encoded_flat)

        return output


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)