import argparse

import numpy as np
import torch

from config import Config
from data_loader import DataLoader
from models import PlacementRNN
from placer import ObjectPlacer
from predict import Predictor
from train import Trainer
from visualize import Visualizer


def set_seed(config):
    """Установка случайного зерна для воспроизводимости"""
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)


def main():
    parser = argparse.ArgumentParser(description='Размещение объектов с помощью RNN')
    parser.add_argument('--mode', type=str, default='predict',
                        choices=['train', 'predict', 'both'],
                        help='Режим работы: train (обучение), predict (предсказание), both (оба)')
    parser.add_argument('--load_model', type=str, default=None,
                        help='Путь к загружаемой модели')
    args = parser.parse_args()

    # Инициализация
    config = Config()
    set_seed(config)

    # Загрузка данных
    data_loader = DataLoader(config)
    distances, sequence, characteristics = data_loader.load_data()
    config.sequence_data = sequence  # Сохраняем данные о связях для визуализации

    # Создание модели
    model = PlacementRNN(config)
    model = model.to(config.DEVICE)

    # Создание планера
    placer = ObjectPlacer(config, distances, sequence, characteristics)

    # Создание визуализатора
    visualizer = Visualizer(config)

    # Режим обучения
    if args.mode in ['train', 'both']:
        print("\n" + "=" * 50)
        print("РЕЖИМ ОБУЧЕНИЯ")
        print("=" * 50)

        trainer = Trainer(config, model, placer)

        if args.load_model:
            trainer.load_model(args.load_model)

        losses = trainer.train()

        # Сохранение модели
        trainer.save_model()

        # Визуализация истории обучения
        visualizer.plot_training_history(losses)

    # Режим предсказания
    if args.mode in ['predict', 'both']:
        print("\n" + "=" * 50)
        print("РЕЖИМ ПРЕДСКАЗАНИЯ")
        print("=" * 50)

        predictor = Predictor(config, model, placer)

        # Загрузка модели, если не была загружена ранее
        if args.mode == 'predict':
            if args.load_model:
                trainer = Trainer(config, model, placer)
                trainer.load_model(args.load_model)
            else:
                trainer = Trainer(config, model, placer)
                trainer.load_model(config.MODEL_SAVE_PATH)

        # Размещение объектов
        grid, positions = predictor.place_all_objects()

        # Сохранение результатов
        predictor.save_results()

        # Визуализация
        visualizer.visualize_placement(grid, positions)

    print("\nГотово!")


if __name__ == "__main__":
    main()
