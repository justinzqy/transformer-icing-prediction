# models/baseline_models.py
import torch
import torch.nn as nn
import math


class LSTMModel(nn.Module):
    """LSTM基准模型 - 对应论文中的CEEMDAN-LSTM和CEEMDAN-SP-LSTM"""

    def __init__(self, input_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.1):
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_dim)
        )

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size = x.size(0)

        # LSTM层
        lstm_out, _ = self.lstm(x)  # lstm_out: (batch_size, seq_len, hidden_dim)

        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]

        # 全连接层
        output = self.fc(last_output)

        return output


class SimpleTransformer(nn.Module):
    """简单Transformer基准模型 - 对应论文中的CEEMDAN-SP-Transformer"""

    def __init__(self, input_dim, d_model=64, nhead=8, num_layers=2,
                 dim_feedforward=256, dropout=0.1, seq_len=24, output_dim=1):
        super(SimpleTransformer, self).__init__()

        self.d_model = d_model
        self.seq_len = seq_len

        # 输入嵌入层
        self.input_embedding = nn.Linear(input_dim, d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout, max_len=seq_len)

        # Transformer编码器层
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

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(d_model * seq_len, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)

        # 输入嵌入
        embedded = self.input_embedding(x)  # (batch_size, seq_len, d_model)

        # 添加位置编码
        embedded = self.positional_encoding(embedded)

        # Transformer编码
        encoded = self.transformer_encoder(embedded)  # (batch_size, seq_len, d_model)

        # 展平并输出
        encoded_flat = encoded.reshape(encoded.size(0), -1)
        output = self.output_layer(encoded_flat)

        return output


class PositionalEncoding(nn.Module):
    """位置编码（用于SimpleTransformer）"""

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


class GRUModel(nn.Module):
    """GRU模型（可选基准）"""

    def __init__(self, input_dim, hidden_dim=64, num_layers=2, output_dim=1, dropout=0.1):
        super(GRUModel, self).__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_dim)
        )

    def forward(self, x):
        # GRU层
        gru_out, _ = self.gru(x)

        # 取最后一个时间步
        last_output = gru_out[:, -1, :]

        # 全连接层
        output = self.fc(last_output)

        return output


class CNN_LSTM_Model(nn.Module):
    """CNN-LSTM混合模型（可选基准）"""

    def __init__(self, input_dim, hidden_dim=64, num_layers=1, output_dim=1):
        super(CNN_LSTM_Model, self).__init__()

        # CNN层用于特征提取
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )

        # 输出层
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)

        # 转置用于CNN
        x_transposed = x.transpose(1, 2)  # (batch_size, input_dim, seq_len)

        # CNN特征提取
        cnn_features = self.cnn(x_transposed)  # (batch_size, 64, new_seq_len)

        # 转置回LSTM需要的格式
        cnn_features = cnn_features.transpose(1, 2)  # (batch_size, new_seq_len, 64)

        # LSTM层
        lstm_out, _ = self.lstm(cnn_features)

        # 取最后一个时间步
        last_output = lstm_out[:, -1, :]

        # 全连接层
        output = self.fc(last_output)

        return output