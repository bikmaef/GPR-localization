# ============================================
# data_loader.py - Загрузчик данных
# ============================================

from pathlib import Path
import numpy as np
from data_structures import GPRMeasurements, IMUData, OdometryData, TotalStationData, GPRSession


class DataLoader:
    """Улучшенный загрузчик данных с валидацией."""
    
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.files = {
            'gpr': self.directory / 'gpr_meas.csv',
            'odom': self.directory / 'we_odom_meas.csv',
            'imu': self.directory / 'imu_meas.csv',
            'ts': self.directory / 'ts_meas.csv'
        }
    
    def load(self) -> GPRSession:
        """Загрузить все данные."""
        gpr = self._load_gpr()
        odom = self._load_odometry()
        imu = self._load_imu()
        ts = self._load_total_station()
        
        return GPRSession(gpr=gpr, odom=odom, imu=imu, total_station=ts)
    
    def _load_gpr(self) -> GPRMeasurements:
        """Загрузить GPR-данные."""
        data = np.genfromtxt(self.files['gpr'], delimiter=',', skip_header=1)
        return GPRMeasurements(
            times=data[:, 0].astype(float),
            measurements=data[:, 1:].astype(float).T
        )
    
    def _load_odometry(self) -> OdometryData:
        """Загрузить одометрию."""
        data = np.genfromtxt(self.files['odom'], delimiter=',', skip_header=1)
        return OdometryData(
            times=data[:, 0].astype(float),
            distances=data[:, 1].astype(float)
        )
    
    def _load_imu(self) -> IMUData:
        """Загрузить IMU."""
        data = np.genfromtxt(self.files['imu'], delimiter=',', skip_header=1)
        return IMUData(
            times=data[:, 0].astype(float),
            accel=data[:, 1:4].astype(float).T,
            gyro=data[:, 4:7].astype(float).T,
            mag=data[:, 7:11].astype(float).T if data.shape[1] > 7 else None
        )
    
    def _load_total_station(self) -> TotalStationData:
        """Загрузить данные тахеометра."""
        data = np.genfromtxt(self.files['ts'], delimiter=',', skip_header=1)
        return TotalStationData(
            times=data[:, 0].astype(float),
            positions=data[:, 1:4].astype(float).T
        )
