import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


class Visualizer:
    def __init__(self, config):
        self.config = config

    def visualize_placement(self, grid, positions, title=None, save_path=None):
        """Визуализация размещения объектов"""
        if save_path is None:
            save_path = self.config.PLOT_PATH

        # Создаем два подграфика
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        # ============ ПЕРВЫЙ ГРАФИК: Полная область 250x250 ============
        ax1 = axes[0]

        # Создаем карту для отображения занятых ячеек
        display_grid = np.zeros((self.config.AREA_SIZE, self.config.AREA_SIZE, 3))
        display_grid[:, :] = [0.95, 0.95, 0.95]  # Светло-серый фон

        # Размер маркера объекта (адаптивный)
        marker_size = max(2, 250 // 50)

        for i, (x, y) in enumerate(positions):
            # Рисуем круг для каждого объекта
            circle = plt.Circle((y, x), marker_size, color='red', alpha=0.7, linewidth=1, fill=True)
            ax1.add_patch(circle)
            ax1.text(y, x, str(i + 1), color='white', ha='center', va='center',
                     fontsize=8, fontweight='bold')

        ax1.set_xlim(0, self.config.AREA_SIZE)
        ax1.set_ylim(self.config.AREA_SIZE, 0)
        ax1.set_xlabel('X координата', fontsize=12)
        ax1.set_ylabel('Y координата', fontsize=12)
        ax1.set_title(
            f'Полная область {self.config.AREA_SIZE}x{self.config.AREA_SIZE}\n(отмечены {len(positions)} объектов)',
            fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_aspect('equal')

        # ============ ВТОРОЙ ГРАФИК: Только область размещения объектов ============
        ax2 = axes[1]

        if positions:
            # Находим границы области, где реально размещены объекты
            xs = [pos[0] for pos in positions]
            ys = [pos[1] for pos in positions]

            # Определяем минимальные и максимальные координаты с отступами
            x_min = min(xs)
            x_max = max(xs)
            y_min = min(ys)
            y_max = max(ys)

            # Добавляем отступ для наглядности (10% от размера области)
            margin_x = max(1, int((x_max - x_min) * 0.2)) if x_max > x_min else 5
            margin_y = max(1, int((y_max - y_min) * 0.2)) if y_max > y_min else 5

            # Корректируем границы с отступами
            x_min = max(0, x_min - margin_x)
            x_max = min(self.config.AREA_SIZE, x_max + margin_x)
            y_min = max(0, y_min - margin_y)
            y_max = min(self.config.AREA_SIZE, y_max + margin_y)

            # Создаем матрицу для отображения объектов
            object_grid = np.zeros((x_max - x_min + 1, y_max - y_min + 1))

            for i, (x, y) in enumerate(positions):
                obj_x = x - x_min
                obj_y = y - y_min
                object_grid[obj_x, obj_y] = i + 1

            # Отображаем сетку объектов
            im = ax2.imshow(object_grid, cmap='tab20', interpolation='nearest',
                            extent=[y_min, y_max + 1, x_max + 1, x_min],
                            vmin=0, vmax=len(positions))

            # Добавляем номера объектов
            for i, (x, y) in enumerate(positions):
                ax2.text(y, x, str(i + 1), color='white', ha='center', va='center',
                         fontsize=12, fontweight='bold')

            # Настройка сетки (каждая клетка = 1 пиксель)
            ax2.set_xticks(np.arange(y_min, y_max + 2, 1))
            ax2.set_yticks(np.arange(x_min, x_max + 2, 1))
            ax2.set_xticklabels([])
            ax2.set_yticklabels([])
            ax2.grid(True, color='gray', linewidth=0.5, alpha=0.5)

            # Добавляем цветовую шкалу
            cbar = plt.colorbar(im, ax=ax2, label='Номер объекта', shrink=0.8)

            # Размер области
            area_width = y_max - y_min + 1
            area_height = x_max - x_min + 1
            ax2.set_title(f'Область размещения объектов\n{area_width}x{area_height} (каждая клетка = 1 пиксель)',
                          fontsize=12, fontweight='bold')

        else:
            ax2.text(0.5, 0.5, 'Нет размещенных объектов',
                     ha='center', va='center', transform=ax2.transAxes, fontsize=14)
            ax2.set_title('Область размещения', fontsize=12)

        ax2.set_aspect('equal')
        ax2.set_xlabel('X координата', fontsize=12)
        ax2.set_ylabel('Y координата', fontsize=12)

        plt.tight_layout()

        if self.config.SAVE_PLOT:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"График сохранен в {save_path}")

        plt.show()

        # Вывод статистики
        self.print_statistics(positions)

    def visualize_placement_detailed(self, grid, positions, save_path=None):
        """Детальная визуализация с тремя видами"""
        if save_path is None:
            save_path = self.config.PLOT_PATH.replace('.png', '_detailed.png')

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # ============ 1. Полная область 250x250 ============
        ax1 = axes[0]

        for i, (x, y) in enumerate(positions):
            circle = plt.Circle((y, x), 2, color='red', alpha=0.7)
            ax1.add_patch(circle)
            ax1.text(y, x, str(i + 1), color='white', ha='center', va='center', fontsize=6)

        ax1.set_xlim(0, self.config.AREA_SIZE)
        ax1.set_ylim(self.config.AREA_SIZE, 0)
        ax1.set_title(f'Полная область {self.config.AREA_SIZE}x{self.config.AREA_SIZE}', fontsize=12)
        ax1.grid(True, alpha=0.2)
        ax1.set_aspect('equal')

        # ============ 2. Только область размещения (клетки 1x1) ============
        ax2 = axes[1]

        if positions:
            # Находим точные границы размещения
            xs = [pos[0] for pos in positions]
            ys = [pos[1] for pos in positions]

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            # Создаем матрицу точного размера
            height = x_max - x_min + 1
            width = y_max - y_min + 1

            object_grid = np.zeros((height, width))

            for i, (x, y) in enumerate(positions):
                object_grid[x - x_min, y - y_min] = i + 1

            im = ax2.imshow(object_grid, cmap='tab20', interpolation='nearest',
                            extent=[y_min - 0.5, y_max + 0.5, x_max + 0.5, x_min - 0.5])

            # Добавляем номера объектов
            for i, (x, y) in enumerate(positions):
                ax2.text(y, x, str(i + 1), color='white', ha='center', va='center',
                         fontsize=12, fontweight='bold')

            # Настройка сетки (каждая клетка = 1x1)
            ax2.set_xticks(np.arange(y_min, y_max + 2, 1))
            ax2.set_yticks(np.arange(x_min, x_max + 2, 1))
            ax2.set_xticklabels([])
            ax2.set_yticklabels([])
            ax2.grid(True, color='gray', linewidth=0.5)

            ax2.set_title(f'Область размещения\n{width}x{height} (каждая клетка = 1 пиксель)',
                          fontsize=12, fontweight='bold')
            plt.colorbar(im, ax=ax2, label='Номер объекта')

        ax2.set_aspect('equal')

        # ============ 3. Схема технологических связей ============
        ax3 = axes[2]

        # Создаем круговую диаграмму связей
        num_obj = len(positions)

        if num_obj > 0:
            # Нормализуем координаты для кругового расположения
            angles = np.linspace(0, 2 * np.pi, num_obj, endpoint=False)

            # Рисуем объекты по кругу
            radius = 0.4
            for i in range(num_obj):
                x = 0.5 + radius * np.cos(angles[i])
                y = 0.5 + radius * np.sin(angles[i])
                circle = plt.Circle((x, y), 0.08, color='lightblue', ec='black', linewidth=2)
                ax3.add_patch(circle)
                ax3.text(x, y, str(i + 1), ha='center', va='center', fontsize=12, fontweight='bold')

            # Рисуем связи на основе технологической последовательности
            if hasattr(self.config, 'sequence_data') and self.config.sequence_data is not None:
                seq_data = self.config.sequence_data[:num_obj, :num_obj]
                for i in range(num_obj):
                    for j in range(num_obj):
                        if i != j and seq_data[i, j] == 1:
                            start_x = 0.5 + radius * np.cos(angles[i])
                            start_y = 0.5 + radius * np.sin(angles[i])
                            end_x = 0.5 + radius * np.cos(angles[j])
                            end_y = 0.5 + radius * np.sin(angles[j])

                            ax3.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                                         arrowprops=dict(arrowstyle='->', lw=1.5, color='red', alpha=0.6))

        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.set_title('Схема технологических связей', fontsize=12)
        ax3.set_aspect('equal')
        ax3.axis('off')

        plt.tight_layout()

        if self.config.SAVE_PLOT:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Детальный график сохранен в {save_path}")

        plt.show()

    def print_statistics(self, positions):
        """Вывод статистики размещения"""
        print("\n" + "=" * 60)
        print("СТАТИСТИКА РАЗМЕЩЕНИЯ ОБЪЕКТОВ")
        print("=" * 60)
        print(f"Всего объектов: {len(positions)}")

        if len(positions) == 0:
            return

        # Координаты
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]

        print(f"\nГраницы области размещения:")
        print(f"  X: от {min(xs)} до {max(xs)} (ширина: {max(xs) - min(xs) + 1})")
        print(f"  Y: от {min(ys)} до {max(ys)} (высота: {max(ys) - min(ys) + 1})")

        # Вычисляем расстояния между объектами
        distances_between = []
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                dist = np.sqrt((positions[i][0] - positions[j][0]) ** 2 +
                               (positions[i][1] - positions[j][1]) ** 2)
                distances_between.append(dist)

        if distances_between:
            print(f"\nРасстояния между объектами:")
            print(f"  Среднее расстояние: {np.mean(distances_between):.2f}")
            print(f"  Минимальное расстояние: {np.min(distances_between):.2f}")
            print(f"  Максимальное расстояние: {np.max(distances_between):.2f}")

        print(f"\nКоординаты объектов:")
        print("  № объекта |  X  |  Y  |  Соседи")
        print("  " + "-" * 35)

        for i, (x, y) in enumerate(positions):
            # Находим соседей (расстояние <= 5)
            neighbors = []
            for j, (x2, y2) in enumerate(positions):
                if i != j:
                    dist = np.sqrt((x - x2) ** 2 + (y - y2) ** 2)
                    if dist <= 5:
                        neighbors.append(j + 1)

            neighbors_str = str(neighbors) if neighbors else "нет"
            print(f"     {i + 1:2d}     |  {x:3d} | {y:3d} | {neighbors_str}")

    def plot_training_history(self, losses):
        """Визуализация истории обучения"""
        plt.figure(figsize=(10, 6))
        plt.plot(losses, linewidth=2, color='blue', label='Training Loss')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss History', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Добавляем сглаженную кривую
        if len(losses) > 10:
            try:
                from scipy.ndimage import gaussian_filter1d
                smoothed = gaussian_filter1d(losses, sigma=2)
                plt.plot(smoothed, linewidth=2, color='red', alpha=0.7, label='Smoothed')
                plt.legend()
            except ImportError:
                pass

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        plt.show()
