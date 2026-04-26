# ============================================
# preprocessing.py - Конвейер предобработки
# ============================================

from typing import List, Optional, Callable
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from skimage.restoration import denoise_wavelet

from base import Filter, GPRConfig


class DewowFilter(Filter):
    """Векторизованный Dewow фильтр."""
    
    def __init__(self, degree: int = 3):
        self.degree = degree
    
    def apply(self, data: np.ndarray) -> np.ndarray:
        """Векторизованная полиномиальная коррекция."""
        if data.size == 0:
            return data
        
        n_samples, n_traces = data.shape
        x = np.arange(n_samples)
        
        result = np.zeros_like(data)
        for i in range(n_traces):
            trace = data[:, i]
            if len(trace) > self.degree:
                x_norm = (x - x.mean()) / x.std() if x.std() > 0 else x
                coeffs = np.polyfit(x_norm, trace, self.degree)
                pred = np.polyval(coeffs, x_norm)
                result[:, i] = trace - pred
            else:
                result[:, i] = trace
        
        return result
    
    def get_params(self) -> dict:
        return {"type": "dewow", "degree": self.degree}


class FIRBandpassFilter(Filter):
    """Адаптивный FIR полосовой фильтр."""
    
    def __init__(self, num_taps: int, min_freq: float, 
                 max_freq: float, sampling_freq: float):
        self.num_taps = num_taps
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.fs = sampling_freq
        self._kernel: Optional[np.ndarray] = None
    
    def _design_kernel(self, n_samples: int) -> np.ndarray:
        """Спроектировать ядро фильтра с адаптацией к длине сигнала."""
        if n_samples < 100:
            effective_taps = min(self.num_taps, 21)
        elif n_samples < 300:
            effective_taps = min(self.num_taps, 51)
        else:
            effective_taps = self.num_taps
        
        if effective_taps % 2 == 0:
            effective_taps -= 1
        
        if effective_taps < 3:
            return np.array([1.0])
        
        nyquist = self.fs / 2
        f_min = max(self.min_freq, self.fs * 0.01)
        f_max = min(self.max_freq, nyquist * 0.95)
        
        kernel = signal.firwin(
            numtaps=effective_taps,
            cutoff=[f_min, f_max],
            window='hamming',
            pass_zero='bandpass',
            fs=self.fs
        )
        return kernel
    
    def apply(self, data: np.ndarray) -> np.ndarray:
        if data.size == 0:
            return data
        
        n_samples = data.shape[0]
        kernel = self._design_kernel(n_samples)
        
        if len(kernel) > 1:
            n_fft = 2 ** int(np.ceil(np.log2(n_samples + len(kernel) - 1)))
            kernel_padded = np.zeros(n_fft)
            kernel_padded[:len(kernel)] = kernel
            kernel_fft = np.fft.rfft(kernel_padded)
            
            result = np.zeros_like(data)
            for i in range(data.shape[1]):
                data_fft = np.fft.rfft(data[:, i], n_fft)
                conv_fft = data_fft * kernel_fft
                result[:, i] = np.fft.irfft(conv_fft, n_fft)[:n_samples]
            return result
        else:
            return data
    
    def get_params(self) -> dict:
        return {
            "type": "fir_bandpass",
            "num_taps": self.num_taps,
            "freq_range": [self.min_freq, self.max_freq],
            "fs": self.fs
        }


class SECGainFilter(Filter):
    """Spreading and Exponential Compensation."""
    
    def __init__(self, a: float = 0.01, b: float = 0.0, 
                 threshold: int = 80):
        self.a = a
        self.b = b
        self.threshold = threshold
    
    def _compute_gain(self, n_samples: int) -> np.ndarray:
        """Вычислить кривую усиления."""
        t = np.arange(n_samples)
        gain = (t ** self.b) * np.exp(self.a * t)
        
        if self.threshold < len(gain):
            gain[self.threshold:] = gain[self.threshold]
        
        gain = gain / gain.max()
        return gain
    
    def apply(self, data: np.ndarray) -> np.ndarray:
        if data.size == 0:
            return data
        
        gain = self._compute_gain(data.shape[0])
        return data * gain[:, np.newaxis]
    
    def get_params(self) -> dict:
        return {
            "type": "sec_gain",
            "a": self.a,
            "b": self.b,
            "threshold": self.threshold
        }


class BackgroundRemovalFilter(Filter):
    """Удаление горизонтального фона."""
    
    def __init__(self, window: int = 0):
        self.window = window
    
    def apply(self, data: np.ndarray) -> np.ndarray:
        if self.window <= 0 or data.size == 0:
            return data
        
        if self.window == -1:
            return data - np.mean(data, axis=1, keepdims=True)
        
        if self.window % 2 == 0:
            window = self.window + 1
        
        kernel = np.ones(window) / window
        bg = np.apply_along_axis(
            lambda x: np.convolve(x, kernel, mode='same'),
            axis=1,
            arr=data
        )
        return data - bg
    
    def get_params(self) -> dict:
        return {"type": "background_removal", "window": self.window}


class WaveletDenoisingFilter(Filter):
    """Вейвлет-денойзинг с обработкой ошибок."""
    
    def __init__(self, channel_axis: int = -1):
        self.channel_axis = channel_axis
    
    def apply(self, data: np.ndarray) -> np.ndarray:
        try:
            data_norm = data / (np.abs(data).max() + 1e-8)
            denoised = denoise_wavelet(
                data_norm, 
                channel_axis=self.channel_axis,
                method='BayesShrink',
                mode='soft'
            )
            return denoised * (np.abs(data).max() + 1e-8)
        except Exception as e:
            return gaussian_filter1d(data, sigma=0.5, axis=0)
    
    def get_params(self) -> dict:
        return {"type": "wavelet_denoising"}


class PreprocessingPipeline:
    """Конвейер предобработки с мониторингом."""
    
    def __init__(self, config: GPRConfig):
        self.config = config
        self.filters: List[Filter] = []
        self._build_pipeline()
        self.statistics: List[dict] = []
    
    def _build_pipeline(self):
        """Собрать цепочку фильтров по конфигурации."""
        if self.config.bgr_window != 0:
            self.filters.append(
                BackgroundRemovalFilter(self.config.bgr_window)
            )
        
        self.filters.append(DewowFilter(self.config.dewow_degree))
        
        self.filters.append(
            FIRBandpassFilter(
                self.config.fir_num_taps,
                self.config.fir_min_freq,
                self.config.fir_max_freq,
                self.config.fir_sampling_freq
            )
        )
        
        self.filters.append(
            SECGainFilter(
                self.config.sec_gain_a,
                self.config.sec_gain_b,
                self.config.sec_gain_threshold
            )
        )
        
        if self.config.use_wavelet:
            self.filters.append(
                WaveletDenoisingFilter(self.config.wavelet_channel_axis)
            )
    
    def process(self, data: np.ndarray, track_stats: bool = True) -> np.ndarray:
        """Обработать данные через весь конвейер."""
        result = data.copy()
        
        for filt in self.filters:
            result = filt.apply(result)
            
            if track_stats:
                self.statistics.append({
                    "filter": filt.get_params(),
                    "mean": float(np.mean(result)),
                    "std": float(np.std(result)),
                    "min": float(np.min(result)),
                    "max": float(np.max(result))
                })
        
        return result
    
    def get_statistics(self) -> List[dict]:
        """Получить статистику по этапам обработки."""
        return self.statistics
