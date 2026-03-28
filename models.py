import torch
import torch.nn as nn


class PlacementRNN(nn.Module):
    """Рекуррентная сеть для последовательного размещения объектов"""

    def __init__(self, config):
        super(PlacementRNN, self).__init__()
        self.config = config
        self.hidden_size = config.HIDDEN_SIZE

        self.lstm = nn.LSTM(
            config.INPUT_SIZE,
            config.HIDDEN_SIZE,
            batch_first=True,
            num_layers=config.NUM_LAYERS,
            dropout=0.2 if config.NUM_LAYERS > 1 else 0
        )
        self.fc1 = nn.Linear(config.HIDDEN_SIZE, 128)
        self.fc2 = nn.Linear(128, config.OUTPUT_SIZE)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, hidden=None):
        """
        Args:
            x: входные данные shape (batch_size, seq_len, input_size)
            hidden: начальное скрытое состояние
        Returns:
            output: предсказанные координаты shape (batch_size, output_size)
            hidden: конечное скрытое состояние
        """
        lstm_out, (hidden_out, cell_out) = self.lstm(x, hidden)
        last_output = lstm_out[:, -1, :]
        x = self.relu(self.fc1(last_output))
        x = self.dropout(x)
        output = self.fc2(x)
        return output, (hidden_out, cell_out)

    def init_hidden(self, batch_size):
        """Инициализация скрытого состояния"""
        return (torch.zeros(self.config.NUM_LAYERS, batch_size, self.config.HIDDEN_SIZE),
                torch.zeros(self.config.NUM_LAYERS, batch_size, self.config.HIDDEN_SIZE))
