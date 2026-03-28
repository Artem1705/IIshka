import torch


class ObjectPlacer:
    """Класс для последовательного размещения объектов"""

    def __init__(self, config, distances, sequence, characteristics):
        self.config = config
        self.area_size = config.AREA_SIZE
        self.distances = distances
        self.sequence = sequence
        self.characteristics = characteristics
        self.num_objects = characteristics.shape[0]

        # Состояние размещения
        self.reset()

    def reset(self):
        """Сброс состояния размещения"""
        self.grid = torch.zeros((self.area_size, self.area_size))
        self.placed_objects = []
        self.positions = []

    def get_available_positions(self):
        """Получение списка доступных позиций"""
        available = torch.where(self.grid == 0)
        return list(zip(available[0].tolist(), available[1].tolist()))

    def get_object_features(self, obj_idx):
        """Формирование признаков для текущего объекта с учетом уже размещенных"""
        # Характеристики текущего объекта
        obj_char = self.characteristics[obj_idx]

        # Усредненные характеристики уже размещенных объектов
        if self.placed_objects:
            placed_features = self.characteristics[self.placed_objects].mean(dim=0)
        else:
            placed_features = torch.zeros(3)

        # Технологическая связь с уже размещенными объектами
        if self.placed_objects:
            tech_relations = self.sequence[obj_idx, self.placed_objects].mean()
        else:
            tech_relations = torch.tensor(0.0)

        # Расстояния до уже размещенных объектов
        if self.placed_objects and self.positions:
            distances_to_placed = self.distances[obj_idx, self.placed_objects].mean()
        else:
            distances_to_placed = torch.tensor(0.0)

        # Информация о текущей заполненности сетки
        grid_density = (self.grid > 0).float().mean()

        # Прогресс размещения
        progress = len(self.placed_objects) / self.num_objects

        # Объединяем все признаки
        features = torch.cat([
            obj_char,  # 3
            placed_features,  # 3
            torch.tensor([tech_relations]),  # 1
            torch.tensor([distances_to_placed]),  # 1
            torch.tensor([grid_density]),  # 1
            torch.tensor([progress])  # 1
        ])

        return features

    def place_object(self, position, obj_idx):
        """Размещение объекта в указанной позиции"""
        x, y = position
        self.grid[x, y] = obj_idx + 1  # +1 чтобы 0 означал свободно
        self.placed_objects.append(obj_idx)
        self.positions.append((x, y))

    def create_training_data(self, num_samples):
        """Создание обучающих данных"""
        X_data = []
        y_data = []

        for _ in range(num_samples):
            self.reset()

            for step in range(self.num_objects):
                features = self.get_object_features(step)
                available = self.get_available_positions()

                if not available:
                    break

                # Выбираем случайную позицию
                import random
                position = random.choice(available)

                X_data.append(features)
                target_pos = torch.tensor([position[0] / self.area_size,
                                           position[1] / self.area_size])
                y_data.append(target_pos)
                self.place_object(position, step)

        return torch.stack(X_data), torch.stack(y_data)
