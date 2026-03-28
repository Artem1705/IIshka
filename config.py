import torch


class Config:
    # Параметры области
    AREA_SIZE = 250
    NUM_OBJECTS = 10

    # Параметры модели
    INPUT_SIZE = 10  # 3+3+1+1+1+1
    HIDDEN_SIZE = 128
    OUTPUT_SIZE = 2
    NUM_LAYERS = 2

    # Параметры обучения
    EPOCHS = 200
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_SAMPLES = 500  # Количество примеров для обучения

    # Параметры сохранения
    MODEL_SAVE_PATH = 'saved_models/placement_model.pth'
    CHECKPOINT_PATH = 'saved_models/checkpoint.pth'
    RESULTS_PATH = 'saved_models/placement_results.pkl'

    # Параметры данных
    DISTANCES_FILE = 'Минимальные расстояния.xlsx'
    SEQUENCE_FILE = 'Технологическая последовательность.xlsx'
    CHARACTERISTICS_FILE = 'Характеристики объектов.xlsx'

    # Параметры визуализации
    SAVE_PLOT = True
    PLOT_PATH = 'placement_result.png'

    # Устройство
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Случайное зерно для воспроизводимости
    SEED = 42

    def load_sequence_data(self, sequence_tensor):
        """Загрузка данных о технологической последовательности для визуализации"""
        self.sequence_data = sequence_tensor
