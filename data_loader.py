import pandas as pd
import torch


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.distances = None
        self.sequence = None
        self.characteristics = None

    def load_data(self):
        """Загрузка данных из Excel файлов"""
        print("Загрузка данных...")

        # Загрузка минимальных расстояний
        distances_df = pd.read_excel(self.config.DISTANCES_FILE, index_col=0)
        self.distances = torch.tensor(distances_df.values, dtype=torch.float32)

        # Загрузка технологической последовательности
        sequence_df = pd.read_excel(self.config.SEQUENCE_FILE, index_col=0)
        sequence_df = sequence_df.apply(pd.to_numeric, errors='coerce').fillna(0)
        self.sequence = torch.tensor(sequence_df.values, dtype=torch.float32)

        # Загрузка характеристик объектов
        characteristics_df = pd.read_excel(self.config.CHARACTERISTICS_FILE, index_col=0)
        char_data = characteristics_df[['Длина', 'Ширина', 'Радиус']]
        char_data = char_data.apply(pd.to_numeric, errors='coerce').fillna(0)
        self.characteristics = torch.tensor(char_data.values, dtype=torch.float32)

        print(f"Загружено {self.characteristics.shape[0]} объектов")
        print(f"Размер матрицы расстояний: {self.distances.shape}")
        print(f"Размер матрицы последовательности: {self.sequence.shape}")

        return self.distances, self.sequence, self.characteristics

    def get_num_objects(self):
        return self.characteristics.shape[0]
