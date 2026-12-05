import torch
import torch.nn as nn


class TrajectoryNet(nn.Module):
    def __init__(self, encoder, historySteps, pastFeatureCount, horizonSteps, useStatic, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.useStatic = useStatic
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        if encoder == "mlp":
            self.pastLayer1 = nn.Linear(historySteps * pastFeatureCount, 128)
            self.pastLayer2 = nn.Linear(128, 64)
        elif encoder == "gru":
            self.gru = nn.GRU(pastFeatureCount, 64, num_layers=2, batch_first=True, dropout=dropout)
        else:
            raise ValueError("Unknown encoder: " + encoder)

        self.futureLayer = nn.Linear(horizonSteps, 32)

        headInputSize = 64 + 32
        if useStatic:
            headInputSize = headInputSize + 1
        self.headLayer1 = nn.Linear(headInputSize, 128)
        self.headLayer2 = nn.Linear(128, 128)
        self.output = nn.Linear(128, horizonSteps)

        self.basalLinear = nn.Linear(horizonSteps, horizonSteps, bias=False)

    def encode_past(self, past):
        if self.encoder == "mlp":
            x = torch.flatten(past, 1)
            x = self.dropout(self.activation(self.pastLayer1(x)))
            x = self.activation(self.pastLayer2(x))
            return x
        sequence, lastHidden = self.gru(past)
        return lastHidden[-1]

    def forward(self, past, future, static):
        encodedPast = self.encode_past(past)
        encodedFuture = self.activation(self.futureLayer(future))

        parts = [encodedPast, encodedFuture]
        if self.useStatic:
            parts.append(static)
        x = torch.cat(parts, dim=1)

        x = self.dropout(self.activation(self.headLayer1(x)))
        x = self.activation(self.headLayer2(x))
        return self.output(x) + self.basalLinear(future)
