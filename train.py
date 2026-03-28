import os
import pickle

import torch
import torch.optim as optim

from config import Config


class Trainer:
    def __init__(self, config, model, placer):
        self.config = config
        self.model = model
        self.placer = placer
        self.criterion = torch.nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

        # История обучения
        self.train_losses = []

    def train(self):
        """Обучение модели"""
        print("Создание обучающих данных...")
        X_train, y_train = self.placer.create_training_data(self.config.NUM_SAMPLES)
        print(f"Создано {len(X_train)} обучающих примеров")

        # Перенос на устройство
        X_train = X_train.to(self.config.DEVICE)
        y_train = y_train.to(self.config.DEVICE)

        dataset_size = len(X_train)
        print(f"\nНачало обучения на {self.config.DEVICE}...")

        for epoch in range(self.config.EPOCHS):
            self.model.train()
            total_loss = 0

            # Перемешивание данных
            perm = torch.randperm(dataset_size)
            X_train = X_train[perm]
            y_train = y_train[perm]

            for i in range(0, dataset_size, self.config.BATCH_SIZE):
                batch_X = X_train[i:i + self.config.BATCH_SIZE].unsqueeze(1)
                batch_y = y_train[i:i + self.config.BATCH_SIZE]

                self.optimizer.zero_grad()
                output, _ = self.model(batch_X)
                loss = self.criterion(output, batch_y)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / (dataset_size / self.config.BATCH_SIZE)
            self.train_losses.append(avg_loss)

            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch + 1}/{self.config.EPOCHS}], Loss: {avg_loss:.4f}')

        print("Обучение завершено!")
        return self.train_losses

    def save_model(self, path=None):
        """Сохранение модели"""
        if path is None:
            path = self.config.MODEL_SAVE_PATH

        # Создаем директорию, если её нет
        os.makedirs(os.path.dirname(path), exist_ok=True)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses
        }, path)
        print(f"Модель сохранена в {path}")

    def load_model(self, path):
        """Загрузка модели с автоматическим выбором режима"""
        try:
            # Сначала пробуем с weights_only=True
            torch.serialization.add_safe_globals([Config])
            checkpoint = torch.load(path, map_location=self.config.DEVICE, weights_only=True)
        except (AttributeError, TypeError, pickle.UnpicklingError) as e:
            # Если не получается, используем weights_only=False
            print(f"Предупреждение: не удалось загрузить с weights_only=True, пробуем без ограничений...")
            checkpoint = torch.load(path, map_location=self.config.DEVICE, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        print(f"Модель загружена из {path}")
