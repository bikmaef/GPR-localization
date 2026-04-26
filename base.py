# ============================================
# base.py - Базовые абстракции и конфигурации
# ============================================

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol, Optional, List, Tuple, Dict, Any
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GPRConfig:
    """Конфигурация обработки GPR."""
    # Dewow parameters
    dewow_degree: int = 3
    
    # FIR filter parameters
    fir_num_taps: int = 51
    fir_min_freq: float = 200e6  # Hz
    fir_max_freq: float = 850e6  # Hz
    fir_sampling_freq: float = 5e9  # Hz
    
    # SEC gain parameters
    sec_gain_a: float = 0.01
    sec_gain_b: float = 0.0
    sec_gain_threshold: int = 80
    
    # Background removal
    bgr_window: int = 0
    
    # Wavelet denoising
    use_wavelet: bool = True
    wavelet_channel_axis: int = -1
    
    # Trajectory segmentation
    butter_order: int = 3
    butter_wn: float = 0.02
    accel_threshold: float = 0.0003
    gyro_threshold: float = 0.1
    gyro_distance: int = 2000
    min_segment_dist: float = 1.0  # meters


@dataclass
class GeoPoint:
    """Географическая точка с метаданными."""
    x: float  # Easting
    y: float  # Northing
    z: float = 0.0  # Elevation
    timestamp: Optional[float] = None
    
    def distance_to(self, other: 'GeoPoint') -> float:
        """Евклидово расстояние до другой точки."""
        return np.sqrt((self.x - other.x)**2 + 
                      (self.y - other.y)**2 + 
                      (self.z - other.z)**2)


class Filter(Protocol):
    """Протокол для всех фильтров."""
    
    def apply(self, data: NDArray) -> NDArray:
        """Применить фильтр к данным."""
        ...
    
    def get_params(self) -> dict:
        """Получить параметры фильтра."""
        ...


class FeatureExtractor(ABC):
    """Абстрактный базовый класс для извлечения признаков."""
    
    @abstractmethod
    def fit(self, data: List[NDArray]) -> None:
        """Обучить экстрактор на наборе данных."""
        pass
    
    @abstractmethod
    def transform(self, data: NDArray) -> NDArray:
        """Преобразовать данные в признаки."""
        pass
    
    @abstractmethod
    def transform_batch(self, data: List[NDArray]) -> NDArray:
        """Преобразовать батч данных."""
        pass
    
    def fit_transform(self, data: List[NDArray]) -> NDArray:
        """Обучить и преобразовать."""
        self.fit(data)
        return self.transform_batch(data)
