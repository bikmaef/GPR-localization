# ============================================
# data_structures.py - Структуры данных
# ============================================

from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Callable
import numpy as np
from numpy.typing import NDArray
from base import GeoPoint


@dataclass
class GPRMeasurements:
    """Структурированные GPR-измерения с валидацией."""
    times: NDArray  # [n_traces]
    measurements: NDArray  # [n_samples, n_traces]
    ranges: Optional[NDArray] = None  # [n_traces]
    
    def __post_init__(self):
        assert self.measurements.ndim == 2, \
            f"Expected 2D array, got {self.measurements.ndim}D"
        assert len(self.times) == self.measurements.shape[1], \
            f"Times ({len(self.times)}) != traces ({self.measurements.shape[1]})"
        if self.ranges is not None:
            assert len(self.ranges) == self.measurements.shape[1]
    
    @property
    def n_traces(self) -> int:
        return self.measurements.shape[1]
    
    @property
    def n_samples(self) -> int:
        return self.measurements.shape[0]
    
    def get_bscan(self, start_idx: int, end_idx: int) -> NDArray:
        """Извлечь подмножество B-скана."""
        return self.measurements[:, start_idx:end_idx]
    
    def get_window_at_position(self, position: float, 
                                window_size_m: float) -> Tuple[int, int, NDArray]:
        """Получить окно B-скана вокруг позиции (в метрах)."""
        if self.ranges is None:
            raise ValueError("Ranges not synchronized")
        
        center_idx = np.argmin(np.abs(self.ranges - position))
        half_window = int(window_size_m / np.mean(np.diff(self.ranges)))
        start = max(0, center_idx - half_window)
        end = min(self.n_traces, center_idx + half_window)
        return start, end, self.measurements[:, start:end]


@dataclass
class IMUData:
    """Структурированные IMU-данные."""
    times: NDArray
    accel: NDArray  # [3, n_samples] - x, y, z
    gyro: NDArray   # [3, n_samples] - x, y, z
    mag: Optional[NDArray] = None  # [4, n_samples] - w, x, y, z
    
    def __post_init__(self):
        assert self.accel.shape[0] == 3
        assert self.gyro.shape[0] == 3
        assert self.accel.shape[1] == len(self.times)
    
    def get_angular_velocity_z(self) -> NDArray:
        """Получить угловую скорость вокруг Z (повороты)."""
        return self.gyro[2, :]


@dataclass
class OdometryData:
    """Данные одометрии."""
    times: NDArray
    distances: NDArray  # Accumulated distance in meters
    
    def get_velocity(self) -> NDArray:
        """Вычислить скорость как производную расстояния."""
        return np.gradient(self.distances, self.times)
    
    def get_acceleration(self) -> NDArray:
        """Вычислить ускорение."""
        velocity = self.get_velocity()
        return np.gradient(velocity, self.times)


@dataclass
class TotalStationData:
    """Данные тахеометра (ground truth)."""
    times: NDArray
    positions: NDArray  # [3, n_samples] - X, Y, Z
    
    def __post_init__(self):
        assert self.positions.shape[0] == 3
        assert self.positions.shape[1] == len(self.times)
    
    def get_position_at_time(self, time: float) -> np.ndarray:
        """Интерполировать позицию в заданный момент времени."""
        pos = np.array([
            np.interp(time, self.times, self.positions[i, :])
            for i in range(3)
        ])
        return pos


@dataclass
class LatentDescriptor:
    """Латентный дескриптор с географической привязкой."""
    vector: NDArray  # [latent_dim]
    position: GeoPoint
    window_start_idx: int
    window_end_idx: int
    metadata: dict = field(default_factory=dict)
    
    def similarity(self, other: 'LatentDescriptor') -> float:
        """Косинусное сходство с другим дескриптором."""
        return np.dot(self.vector, other.vector) / \
               (np.linalg.norm(self.vector) * np.linalg.norm(other.vector) + 1e-8)


@dataclass
class GPRSession:
    """Полная сессия GPR-данных."""
    gpr: GPRMeasurements
    odom: OdometryData
    imu: IMUData
    total_station: TotalStationData
    
    def synchronize(self):
        """Синхронизировать временные шкалы."""
        from scipy.interpolate import interp1d
        
        # Интерполяция одометрии на времена GPR
        interp_dist = interp1d(
            self.odom.times, 
            self.odom.distances,
            fill_value="extrapolate"
        )
        self.gpr.ranges = interp_dist(self.gpr.times)
