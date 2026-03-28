import os
import pickle
import random

import torch


class Predictor:
    def __init__(self, config, model, placer):
        self.config = config
        self.model = model
        self.placer = placer
        self.model.eval()

    def place_all_objects(self):
        """Размещение всех объектов с помощью обученной модели"""
        self.placer.reset()

        with torch.no_grad():
            for step in range(self.placer.num_objects):
                features = self.placer.get_object_features(step)
                features = features.to(self.config.DEVICE)
                features = features.unsqueeze(0).unsqueeze(1)  # [1, 1, input_size]

                pred_pos, _ = self.model(features)
                pred_x = int(pred_pos[0, 0].item() * self.config.AREA_SIZE)
                pred_y = int(pred_pos[0, 1].item() * self.config.AREA_SIZE)

                # Корректировка координат
                pred_x = max(0, min(pred_x, self.config.AREA_SIZE - 1))
                pred_y = max(0, min(pred_y, self.config.AREA_SIZE - 1))

                # Поиск свободной позиции
                # 🔥 проверка: позиция занята ИЛИ нарушает расстояния
                if self.placer.grid[pred_x, pred_y] != 0 or not self.is_valid_position(pred_x, pred_y, step):
                    available = self.placer.get_available_positions()

                    best_pos = None
                    best_score = float('inf')

                    center = self.config.AREA_SIZE / 2

                    for pos in available:
                        x, y = pos
                        score = 0

                        # 1. расстояния между объектами (ГЛАВНОЕ)
                        for i, (px, py) in enumerate(self.placer.positions):
                            dist = ((x - px) ** 2 + (y - py) ** 2) ** 0.5

                            min_dist = self.placer.distances[step][i].item()

                            if min_dist > 0:
                                # 🔥 хотим близко к min_dist (не меньше!)
                                if dist < min_dist:
                                    score += (min_dist - dist) ** 2 * 10
                                else:
                                    score += (dist - min_dist) ** 2 * 0.1  # не убегать далеко
                            else:
                                # если нет требования — просто не слишком близко
                                score += 1.0 / (dist + 1e-5)

                        # 2. штраф за край (очень мягкий!)
                        margin = self.config.AREA_SIZE * 0.1

                        dist_to_center = ((x - center) ** 2 + (y - center) ** 2) ** 0.5
                        score += dist_to_center * 0.01

                        # 3. немного хаоса
                        score += random.uniform(0, 0.05)

                        if score < best_score:
                            best_score = score
                            best_pos = pos

                        if score < best_score:
                            best_score = score
                            best_pos = pos

                    if best_pos is not None:
                        pred_x, pred_y = best_pos

                self.placer.place_object((pred_x, pred_y), step)
                print(f"Объект {step + 1} размещен на позиции ({pred_x}, {pred_y})")

        return self.placer.grid, self.placer.positions

    def save_results(self, path=None):
        """Сохранение результатов размещения"""
        if path is None:
            path = self.config.RESULTS_PATH

        os.makedirs(os.path.dirname(path), exist_ok=True)

        results = {
            'grid': self.placer.grid,
            'positions': self.placer.positions,
            'placed_objects': self.placer.placed_objects,
            'config': self.config
        }

        with open(path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Результаты сохранены в {path}")

    def load_results(self, path):
        """Загрузка результатов размещения"""
        with open(path, 'rb') as f:
            results = pickle.load(f)

        self.placer.grid = results['grid']
        self.placer.positions = results['positions']
        self.placer.placed_objects = results['placed_objects']
        print(f"Результаты загружены из {path}")

    def is_valid_position(self, x, y, obj_idx):
        for i, (px, py) in enumerate(self.placer.positions):
            dist = ((x - px) ** 2 + (y - py) ** 2) ** 0.5

            # 🔥 минимальное расстояние из таблицы
            min_dist = self.placer.distances[obj_idx][i].item()

            if dist < min_dist:
                return False

        return True