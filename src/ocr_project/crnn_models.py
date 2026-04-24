import torch
import torch.nn as nn
import torchvision.models as models

# =========================
# Common CNN Backbone for CRNN models
# =========================
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2), # Added Dropout

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2) # Added Dropout
        )

    def forward(self, x):
        x = self.net(x)
        return x

# =========================
# CRNN Model Definition (CNN + Bi-LSTM)
# =========================
class CRNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.cnn = CNN()

        # Output of CNN: (B, C=128, H=16, W=32) for 128x64 input
        # Reshape for LSTM: (B, W, C*H) = (B, 32, 128*16 = 2048)
        self.lstm = nn.LSTM(
            input_size=128 * 16, # Features from CNN per timestep = C * H_pooled
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(256, vocab_size) # 256 for bidirectional LSTM output

    def forward(self, x):
        x = self.cnn(x)  # (B, C, H, W)

        b, c, h, w = x.shape

        # Reshape for LSTM: Permute (B, C, H, W) -> (B, W, C, H) -> flatten last two dimensions
        x = x.permute(0, 3, 1, 2).contiguous().view(b, w, c * h) # (B, W, C*H)

        x, _ = self.lstm(x)

        x = self.fc(x)

        return x  # (B, T, V) where T is W from CNN output, V is vocab_size

# =========================
# Self-Attention Module
# =========================
class SelfAttention(nn.Module):
    def __init__(self, hidden_size):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):  # x is (batch_size, sequence_length, hidden_size)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (x.size(-1)**0.5)
        attention_weights = self.softmax(scores)
        context_vector = torch.matmul(attention_weights, V)
        return context_vector

# =========================
# CRNN Model with Self-Attention
# =========================
class CRNNWithAttention(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.cnn = CNN()

        self.lstm = nn.LSTM(
            input_size=128 * 16,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.lstm_dropout = nn.Dropout(0.3) # Dropout after LSTM

        self.attention = SelfAttention(hidden_size=256) # 256 for bidirectional LSTM output

        self.fc = nn.Linear(256, vocab_size)

    def forward(self, x):
        x = self.cnn(x)

        b, c, h, w = x.shape

        x = x.permute(0, 3, 1, 2).contiguous().view(b, w, c * h)

        lstm_out, _ = self.lstm(x)
        lstm_out = self.lstm_dropout(lstm_out)

        attention_out = self.attention(lstm_out)

        return self.fc(attention_out)

if __name__ == '__main__':
    print("CRNN Models loaded.")
    # Example usage
    # dummy_input = torch.randn(1, 3, 64, 128)
    # model = CRNN(37)
    # output = model(dummy_input)
    # print(f"CRNN output shape: {output.shape}") # Expected: (1, 32, 37)

    # model_att = CRNNWithAttention(37)
    # output_att = model_att(dummy_input)
    # print(f"CRNNWithAttention output shape: {output_att.shape}") # Expected: (1, 32, 37)
