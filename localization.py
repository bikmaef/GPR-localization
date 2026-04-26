# ============================================
# localization.py - Система локализации
# ============================================

from typing import Optional, List, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
import numpy as np
from collections import deque
from scipy.spatial.distance import cosine
from scipy.optimize import minimize

from data_structures import GeoPoint, LatentDescriptor
from mapping import ReferenceMap


class LocalizationMode(Enum):
    """Режимы локализации."""
    NEAREST_NEIGHBOR = "nn"
    KNN_WEIGHTED = "knn"
    TEMPORAL_FILTER = "temporal"
    PROBABILISTIC = "probabilistic"
    CONTRASTIVE = "contrastive"  # Новый режим для контрастивного энкодера


@dataclass
class LocalizationConfig:
    """Конфигурация локализации."""
    mode: LocalizationMode = LocalizationMode.KNN_WEIGHTED
    k_neighbors: int = 5
    use_temporal_consistency: bool = True
    max_velocity: float = 2.0  # м/с
    temporal_window: int = 5
    
    n_particles: int = 100
    process_noise: float = 0.1
    measurement_noise: float = 0.5


@dataclass
class LocalizationResult:
    """Результат локализации."""
    position: GeoPoint
    confidence: float
    method: str
    matched_descriptors: List[Tuple[LatentDescriptor, float]]
    raw_candidates: Optional[List[Tuple[GeoPoint, float]]] = None
    timestamp: Optional[float] = None
    window_start_idx: Optional[int] = None
    window_end_idx: Optional[int] = None


class LocalizationEngine:
    """
    Движок локализации на основе сопоставления с эталонной картой.
    Поддерживает как старый ConvAutoencoder, так и новый ContrastiveGPREncoder.
    """
    
    def __init__(self, reference_map: ReferenceMap, 
                 config: LocalizationConfig = None,
                 encoder=None):  # encoder может быть ConvAutoencoder или ContrastiveGPREncoder
        self.map = reference_map
        self.config = config or LocalizationConfig()
        self.encoder = encoder  # Сохраняем энкодер
        self._history: deque = deque(maxlen=self.config.temporal_window)
        self._last_position: Optional[GeoPoint] = None
        self._velocity_estimate: np.ndarray = np.zeros(2)
        self._particles: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None
    
    def localize(self, 
                 bscan_window: np.ndarray,
                 encoder=None,  # Позволяет передать энкодер при вызове
                 timestamp: float = None,
                 window_indices: Tuple[int, int] = None) -> LocalizationResult:
        """
        Определить позицию по окну B-скана.
        
        Args:
            bscan_window: B-скан окно
            encoder: Энкодер (ConvAutoencoder или ContrastiveGPREncoder)
            timestamp: Временная метка
            window_indices: Индексы окна
        """
        # Используем переданный энкодер или сохраненный
        enc = encoder or self.encoder
        
        if enc is None:
            raise ValueError("No encoder provided. Pass encoder to localize() or set in constructor.")
        
        # 1. Извлечь дескриптор
        latent_vector = self._encode_window(enc, bscan_window)
        
        # 2. Найти ближайших в карте
        matches = self.map.query(latent_vector, k=self.config.k_neighbors)
        
        if not matches:
            return LocalizationResult(
                position=GeoPoint(0, 0),
                confidence=0.0,
                method="failed",
                matched_descriptors=[],
                timestamp=timestamp,
                window_start_idx=window_indices[0] if window_indices else None,
                window_end_idx=window_indices[1] if window_indices else None
            )
        
        # 3. Применить стратегию локализации
        if self.config.mode == LocalizationMode.NEAREST_NEIGHBOR:
            position, confidence = self._nn_strategy(matches)
        elif self.config.mode == LocalizationMode.KNN_WEIGHTED:
            position, confidence = self._knn_weighted_strategy(matches, latent_vector)
        elif self.config.mode == LocalizationMode.TEMPORAL_FILTER:
            position, confidence = self._temporal_strategy(matches, latent_vector)
        elif self.config.mode == LocalizationMode.CONTRASTIVE:
            position, confidence = self._contrastive_strategy(matches, latent_vector)
        else:
            position, confidence = self._nn_strategy(matches)
        
        # 4. Проверка на допустимость
        if self._last_position is not None:
            jump = position.distance_to(self._last_position)
            time_delta = 0.1
            if jump > self.config.max_velocity * time_delta * 2:
                predicted = self._predict_position()
                if predicted.distance_to(self._last_position) < jump:
                    position = predicted
                    confidence *= 0.8
        
        result = LocalizationResult(
            position=position,
            confidence=confidence,
            method=self.config.mode.value,
            matched_descriptors=matches,
            raw_candidates=[(m[0].position, m[1]) for m in matches],
            timestamp=timestamp,
            window_start_idx=window_indices[0] if window_indices else None,
            window_end_idx=window_indices[1] if window_indices else None
        )
        
        self._history.append(result)
        self._last_position = position
        if len(self._history) > 1:
            self._update_velocity()
        
        return result
    
    def _encode_window(self, encoder, bscan_window: np.ndarray) -> np.ndarray:
        """
        Кодирование окна в латентный вектор.
        Поддерживает разные типы энкодеров.
        """
        # Приводим к правильному формату
        if bscan_window.ndim == 2:
            # (H, W) -> (1, 1, H, W)
            input_tensor = bscan_window[np.newaxis, np.newaxis, ...]
        elif bscan_window.ndim == 3 and bscan_window.shape[0] == 1:
            # (1, H, W) -> (1, 1, H, W)
            input_tensor = bscan_window[:, np.newaxis, :, :]
        elif bscan_window.ndim == 3 and bscan_window.shape[-1] == 1:
            # (H, W, 1) -> (1, 1, H, W)
            input_tensor = bscan_window.transpose(2, 0, 1)[np.newaxis, ...]
        elif bscan_window.ndim == 4:
            # (1, 1, H, W) уже правильный формат
            input_tensor = bscan_window
        else:
            raise ValueError(f"Unexpected window shape: {bscan_window.shape}")
        
        # Определяем тип энкодера
        encoder_type = type(encoder).__name__
        
        if encoder_type == 'ContrastiveGPREncoder':
            # Новый контрастивный энкодер
            import torch
            device = next(encoder.parameters()).device
            tensor = torch.FloatTensor(input_tensor).to(device)
            
            with torch.no_grad():
                latent = encoder(tensor)
            
            return latent.cpu().numpy().flatten()
        
        elif hasattr(encoder, 'encode'):
            # Старый ConvAutoencoder
            return encoder.encode(bscan_window)[0]
        
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
    
    def _nn_strategy(self, matches: List[Tuple[LatentDescriptor, float]]) -> Tuple[GeoPoint, float]:
        """Простая стратегия ближайшего соседа."""
        best = matches[0]
        confidence = np.exp(-best[1])
        return best[0].position, confidence
    
    def _knn_weighted_strategy(self, 
                                matches: List[Tuple[LatentDescriptor, float]],
                                query_vector: np.ndarray) -> Tuple[GeoPoint, float]:
        """
        Взвешенное среднее k ближайших.
        """
        positions = []
        weights = []
        
        for desc, dist in matches:
            similarity = 1 - cosine(query_vector, desc.vector)
            weight = max(0, similarity)
            
            if weight > 0:
                positions.append([desc.position.x, desc.position.y])
                weights.append(weight)
        
        if not weights:
            return self._nn_strategy(matches)
        
        weights = np.array(weights)
        weights /= weights.sum()
        
        positions = np.array(positions)
        weighted_pos = np.average(positions, axis=0, weights=weights)
        
        variance = np.average(np.sum((positions - weighted_pos)**2, axis=1), 
                             weights=weights)
        confidence = 1 / (1 + np.sqrt(variance))
        
        return GeoPoint(weighted_pos[0], weighted_pos[1]), confidence
    
    def _contrastive_strategy(self,
                               matches: List[Tuple[LatentDescriptor, float]],
                               query_vector: np.ndarray) -> Tuple[GeoPoint, float]:
        """
        Стратегия для контрастивного энкодера.
        Использует косинусное сходство (векторы уже нормализованы).
        """
        positions = []
        similarities = []
        
        for desc, dist in matches:
            # Для контрастивного энкодера dist уже может быть косинусным расстоянием
            similarity = 1 - dist if dist <= 1 else np.exp(-dist)
            positions.append([desc.position.x, desc.position.y])
            similarities.append(similarity)
        
        similarities = np.array(similarities)
        similarities = np.exp(similarities / 0.1)  # Softmax с температурой
        similarities /= similarities.sum()
        
        weighted_pos = np.average(positions, axis=0, weights=similarities)
        confidence = similarities.max()
        
        return GeoPoint(weighted_pos[0], weighted_pos[1]), confidence
    
    def _temporal_strategy(self,
                          matches: List[Tuple[LatentDescriptor, float]],
                          query_vector: np.ndarray) -> Tuple[GeoPoint, float]:
        """
        Стратегия с учетом временной последовательности.
        """
        predicted = self._predict_position()
        
        best_match = None
        best_score = float('inf')
        
        for desc, dist in matches:
            spatial_dist = desc.position.distance_to(predicted)
            score = dist + 0.1 * spatial_dist
            
            if score < best_score:
                best_score = score
                best_match = desc
        
        if best_match:
            alpha = 0.7
            final_x = alpha * best_match.position.x + (1-alpha) * predicted.x
            final_y = alpha * best_match.position.y + (1-alpha) * predicted.y
            
            confidence = np.exp(-best_score)
            return GeoPoint(final_x, final_y), confidence
        
        return self._knn_weighted_strategy(matches, query_vector)
    
    def _predict_position(self) -> GeoPoint:
        """Предсказать позицию на основе скорости."""
        if self._last_position is None:
            return GeoPoint(0, 0)
        
        dt = 0.1
        pred_x = self._last_position.x + self._velocity_estimate[0] * dt
        pred_y = self._last_position.y + self._velocity_estimate[1] * dt
        
        return GeoPoint(pred_x, pred_y, self._last_position.z)
    
    def _update_velocity(self):
        """Обновить оценку скорости."""
        if len(self._history) < 2:
            return
        
        last = self._history[-1].position
        prev = self._history[-2].position
        dt = 0.1
        
        self._velocity_estimate = np.array([
            (last.x - prev.x) / dt,
            (last.y - prev.y) / dt
        ])
    
    def batch_localize(self,
                      bscan_windows: List[np.ndarray],
                      encoder=None,
                      timestamps: List[float] = None) -> List[LocalizationResult]:
        """Локализация последовательности окон."""
        results = []
        
        for i, window in enumerate(bscan_windows):
            ts = timestamps[i] if timestamps and i < len(timestamps) else None
            result = self.localize(window, encoder, timestamp=ts)
            results.append(result)
        
        if len(results) > 3:
            smoothed = self._smooth_trajectory(results)
            return smoothed
        
        return results
    
    def _smooth_trajectory(self, 
                          results: List[LocalizationResult]) -> List[LocalizationResult]:
        """Савицки-Голай сглаживание траектории."""
        try:
            from scipy.signal import savgol_filter
            
            if len(results) < 5:
                return results
            
            x = np.array([r.position.x for r in results])
            y = np.array([r.position.y for r in results])
            
            window = min(5, len(results) // 2 * 2 + 1)
            if window >= 3:
                x_smooth = savgol_filter(x, window, 2)
                y_smooth = savgol_filter(y, window, 2)
                
                for i, r in enumerate(results):
                    r.position.x = x_smooth[i]
                    r.position.y = y_smooth[i]
            
            return results
        except:
            return results

    def _smooth_trajectory(self, 
                          results: List[LocalizationResult]) -> List[LocalizationResult]:
        """Адаптивное сглаживание траектории с учетом поворотов."""
        try:
            from scipy.signal import savgol_filter
            
            if len(results) < 5:
                return results
            
            x = np.array([r.position.x for r in results])
            y = np.array([r.position.y for r in results])
            conf = np.array([r.confidence for r in results])
            
            # 1. Вычисляем углы поворота
            angles = np.zeros(len(results))
            for i in range(1, len(results) - 1):
                v1 = np.array([x[i] - x[i-1], y[i] - y[i-1]])
                v2 = np.array([x[i+1] - x[i], y[i+1] - y[i]])
                
                if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    angles[i] = np.degrees(np.arccos(cos_angle))
            
            # 2. Адаптивное окно сглаживания
            x_smooth = x.copy()
            y_smooth = y.copy()
            
            for i in range(len(results)):
                # Определяем размер окна на основе угла
                if angles[i] > 30:  # Резкий поворот
                    window = 3
                elif angles[i] > 15:  # Умеренный поворот
                    window = 5
                else:  # Прямой участок
                    window = 7
                
                window = min(window, len(results) // 2 * 2 + 1)
                if window >= 3:
                    # Применяем Savitzky-Golay с адаптивным окном
                    if i > window // 2 and i < len(results) - window // 2:
                        # Для внутренних точек
                        idx_start = i - window // 2
                        idx_end = i + window // 2 + 1
                        
                        # Взвешенное среднее с учетом уверенности
                        weights = conf[idx_start:idx_end]
                        weights = np.exp(weights * 2)  # Усиливаем влияние уверенных точек
                        weights = weights / (weights.sum() + 1e-8)
                        
                        x_smooth[i] = np.sum(x[idx_start:idx_end] * weights)
                        y_smooth[i] = np.sum(y[idx_start:idx_end] * weights)
            
            # 3. Калибровка с помощью ground truth (если доступна)
            # (опционально, для постобработки)
            
            for i, r in enumerate(results):
                r.position.x = float(x_smooth[i])
                r.position.y = float(y_smooth[i])
            
            return results
            
        except Exception as e:
            print(f"Smoothing failed: {e}")
            return results
class KalmanFilter:
    """Простой фильтр Калмана для сглаживания траектории."""
    
    def __init__(self, process_noise: float = 0.1, measurement_noise: float = 0.5):
        # Состояние: [x, y, vx, vy]
        self.x = np.zeros(4)
        self.P = np.eye(4) * 100  # Начальная неопределенность
        
        # Матрица перехода
        self.F = np.eye(4)
        self.F[0, 2] = 1.0  # x += vx * dt
        self.F[1, 3] = 1.0  # y += vy * dt
        
        # Матрица измерения (наблюдаем только x, y)
        self.H = np.zeros((2, 4))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        
        # Шумы
        self.Q = np.eye(4) * process_noise
        self.R = np.eye(2) * measurement_noise
        
        self.dt = 0.1  # Временной шаг
    
    def predict(self):
        """Предсказание следующего состояния."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, z: np.ndarray):
        """Обновление на основе измерения."""
        y = z - self.H @ self.x  # Инновация
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        
        return self.x[:2]  # Возвращаем x, y
    
    def smooth_trajectory(self, measurements: List[np.ndarray]) -> List[np.ndarray]:
        """Сглаживание всей траектории."""
        # Forward pass
        forward_states = []
        self.reset()
        
        for z in measurements:
            self.predict()
            state = self.update(z)
            forward_states.append(state.copy())
        
        # Backward pass (RTS smoother)
        backward_states = []
        self.reset()
        
        for z in reversed(measurements):
            self.predict()
            state = self.update(z)
            backward_states.insert(0, state.copy())
        
        # Смешиваем forward и backward
        smoothed = []
        for f, b in zip(forward_states, backward_states):
            smoothed.append((f + b) / 2)
        
        return smoothed
    
    def reset(self):
        """Сброс фильтра."""
        self.x = np.zeros(4)
        self.P = np.eye(4) * 100

class AdaptiveSmoothing:
    """Адаптивное сглаживание траектории с учетом поворотов."""
    
    def __init__(self, window_size: int = 5, angle_threshold: float = 30.0):
        self.window_size = window_size
        self.angle_threshold = angle_threshold  # градусы
    
    @staticmethod
    def calculate_angle(p1, p2, p3):
        """Вычисляет угол между векторами p1->p2 и p2->p3."""
        v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        
        if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
            return 0.0
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))
    
    def smooth(self, positions: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        """
        Адаптивное сглаживание: меньше сглаживания на поворотах,
        больше на прямых участках.
        """
        if len(positions) < 5:
            return positions
        
        smoothed = positions.copy()
        
        for i in range(2, len(positions) - 2):
            # Вычисляем угол в точке i
            angle = self.calculate_angle(
                positions[i-1], positions[i], positions[i+1]
            )
            
            # Адаптивный размер окна: меньше на поворотах
            if angle > self.angle_threshold:
                # Поворот - маленькое окно (сохраняем детали)
                window = min(3, self.window_size // 2)
                kernel = np.ones(window) / window
            else:
                # Прямой участок - большое окно (больше сглаживания)
                window = self.window_size
                kernel = np.ones(window) / window
            
            # Взвешенное сглаживание с учетом уверенности
            start = max(0, i - window // 2)
            end = min(len(positions), i + window // 2 + 1)
            
            weights = confidences[start:end]
            weights = weights / (weights.sum() + 1e-8)
            
            smoothed[i, 0] = np.sum(positions[start:end, 0] * weights)
            smoothed[i, 1] = np.sum(positions[start:end, 1] * weights)
        
        return smoothed