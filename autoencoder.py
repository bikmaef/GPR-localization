import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List, Dict
from dataclasses import dataclass


@dataclass
class ContrastiveConfig:
    input_shape: Tuple[int, int] = (201, 128)
    latent_dim: int = 64
    temperature: float = 0.1
    pos_margin: float = 2.0
    neg_margin: float = 10.0
    learning_rate: float = 0.001


class GPRDataset(Dataset):
    """Датасет с привязкой к координатам тахеометра."""
    
    def __init__(self, windows: List[np.ndarray], positions: np.ndarray, timestamps: np.ndarray):
        """
        windows: список окон B-сканов (каждый 201x128)
        positions: массив координат (X, Y) для каждого окна
        timestamps: временные метки для каждого окна
        """
        self.windows = []
        for w in windows:
            # Убираем лишние размерности
            if w.ndim == 3 and w.shape[-1] == 1:
                w = w.squeeze(-1)  # (201, 128, 1) -> (201, 128)
            if w.ndim == 2:
                w = w[np.newaxis, ...]  # (201, 128) -> (1, 201, 128)
            self.windows.append(torch.FloatTensor(w))
        
        self.positions = torch.FloatTensor(positions)
        self.timestamps = torch.FloatTensor(timestamps)
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        return self.windows[idx], self.positions[idx], self.timestamps[idx]


class ContrastiveGPREncoder(nn.Module):
    """Энкодер с контрастивным обучением на координатах."""
    
    def __init__(self, config: ContrastiveConfig):
        super().__init__()
        self.config = config
        depth, traces = config.input_shape
        
        # Сверточная часть для извлечения признаков
        self.cnn = nn.Sequential(
            # Вход: 1 x 201 x 128
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 100 x 64
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 50 x 32
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 25 x 16
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),  # 4 x 4
        )
        
        # Проекция в латентное пространство
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, config.latent_dim)
        )
        
        # Нормализация латентных векторов (на гиперсферу)
        self.norm = nn.functional.normalize
    
    def forward(self, x):
        # x: (batch, 1, H, W) или (batch, H, W)
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, H, W) -> (batch, 1, H, W)
        elif x.dim() == 5:
            x = x.squeeze(-1)  # (batch, 1, H, W, 1) -> (batch, 1, H, W)
        
        features = self.cnn(x)
        latent = self.projection(features)
        latent = self.norm(latent, dim=1)
        return latent


class CoordinatedContrastiveLoss(nn.Module):
    """Функция потерь, основанная на координатах тахеометра."""
    
    def __init__(self, temperature: float = 0.1, pos_margin: float = 2.0, neg_margin: float = 10.0):
        super().__init__()
        self.temperature = temperature
        self.pos_margin = pos_margin
        self.neg_margin = neg_margin
    
    def forward(self, latent_vectors: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch_size = latent_vectors.shape[0]
        
        # Вычисляем попарные расстояния в пространстве координат
        pos_distances = torch.cdist(positions, positions, p=2)
        
        # Вычисляем косинусное сходство в латентном пространстве
        similarity = torch.mm(latent_vectors, latent_vectors.t())
        similarity = similarity / self.temperature
        
        # Маска positive пар (расстояние < margin)
        pos_mask = (pos_distances < self.pos_margin) & (pos_distances > 0)
        # Маска negative пар (расстояние > margin)
        neg_mask = pos_distances > self.neg_margin
        
        loss = 0.0
        num_pos_pairs = 0
        
        for i in range(batch_size):
            pos_indices = torch.where(pos_mask[i])[0]
            if len(pos_indices) == 0:
                continue
            
            num_pos_pairs += len(pos_indices)
            exp_sim = torch.exp(similarity[i])
            
            pos_sum = torch.sum(exp_sim[pos_indices])
            
            neg_indices = torch.where(neg_mask[i])[0]
            neg_sum = torch.sum(exp_sim[neg_indices]) if len(neg_indices) > 0 else 0.0
            
            all_sum = torch.sum(exp_sim) - exp_sim[i]
            
            loss_i = -torch.log(pos_sum / (pos_sum + neg_sum + 1e-8))
            loss += loss_i
        
        if num_pos_pairs > 0:
            loss = loss / num_pos_pairs
        
        return loss


class GeoContrastiveTrainer:
    """Тренер для контрастивного обучения с геопривязкой."""
    
    def __init__(self, config: ContrastiveConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.encoder = ContrastiveGPREncoder(config).to(self.device)
        self.criterion = CoordinatedContrastiveLoss(
            temperature=config.temperature,
            pos_margin=config.pos_margin,
            neg_margin=config.neg_margin
        )
        self.optimizer = optim.AdamW(self.encoder.parameters(), lr=config.learning_rate, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
    
    def train(self, train_loader: DataLoader, epochs: int = 100) -> Dict[str, List[float]]:
        """Обучение энкодера."""
        print(f"Training on {self.device}")
        
        history = {'loss': [], 'pos_similarity': [], 'neg_similarity': []}
        
        for epoch in range(epochs):
            self.encoder.train()
            total_loss = 0.0
            total_pos_sim = 0.0
            total_neg_sim = 0.0
            
            for batch_idx, (windows, positions, _) in enumerate(train_loader):
                # windows уже должен быть в правильном формате от GPRDataset
                windows = windows.to(self.device)
                positions = positions.to(self.device)
                
                # Forward
                latent = self.encoder(windows)
                
                # Loss
                loss = self.criterion(latent, positions)
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                total_loss += loss.item()
                
                # Мониторинг
                with torch.no_grad():
                    similarity = torch.mm(latent, latent.t())
                    pos_dist = torch.cdist(positions, positions)
                    
                    pos_mask = (pos_dist < self.config.pos_margin) & (pos_dist > 0)
                    neg_mask = pos_dist > self.config.neg_margin
                    
                    if pos_mask.any():
                        total_pos_sim += similarity[pos_mask].mean().item()
                    if neg_mask.any():
                        total_neg_sim += similarity[neg_mask].mean().item()
            
            avg_loss = total_loss / len(train_loader)
            avg_pos_sim = total_pos_sim / len(train_loader)
            avg_neg_sim = total_neg_sim / len(train_loader)
            
            history['loss'].append(avg_loss)
            history['pos_similarity'].append(avg_pos_sim)
            history['neg_similarity'].append(avg_neg_sim)
            
            self.scheduler.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f}, "
                      f"pos_sim: {avg_pos_sim:.4f}, neg_sim: {avg_neg_sim:.4f}")
        
        return history
    
    def encode(self, bscan_window: np.ndarray) -> np.ndarray:
        """Получить латентный вектор для окна."""
        self.encoder.eval()
        
        # Приводим к правильному формату
        if bscan_window.ndim == 2:
            tensor = torch.FloatTensor(bscan_window).unsqueeze(0).unsqueeze(0)
        elif bscan_window.ndim == 3 and bscan_window.shape[-1] == 1:
            tensor = torch.FloatTensor(bscan_window.squeeze(-1)).unsqueeze(0).unsqueeze(0)
        elif bscan_window.ndim == 3:
            tensor = torch.FloatTensor(bscan_window).unsqueeze(0)
        elif bscan_window.ndim == 4:
            tensor = torch.FloatTensor(bscan_window)
        else:
            raise ValueError(f"Unexpected window shape: {bscan_window.shape}")
        
        tensor = tensor.to(self.device)
        
        with torch.no_grad():
            latent = self.encoder(tensor)
        
        return latent.cpu().numpy()
    
    def save(self, path: str):
        """Сохранить модель."""
        torch.save(
            {
                'encoder_state_dict': self.encoder.state_dict(),
                'config': self.config,
            },
            f"{path}.pth",
            pickle_protocol=4  # Используем старый протокол для совместимости
        )
        print(f"✅ Model saved to {path}.pth")
    
    @classmethod
    def load(cls, path: str):
        """Загрузить модель."""
        # Добавляем безопасные глобальные объекты
        from autoencoder import ContrastiveConfig
        torch.serialization.add_safe_globals([ContrastiveConfig])
        
        # Пробуем загрузить с weights_only=True
        try:
            checkpoint = torch.load(f"{path}.pth", map_location='cpu', weights_only=True)
        except Exception as e:
            print(f"Warning: {e}")
            print("Loading with weights_only=False (make sure you trust the source)")
            checkpoint = torch.load(f"{path}.pth", map_location='cpu', weights_only=False)
        
        config = checkpoint['config']
        trainer = cls(config)
        trainer.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        return trainer


class GeoLocalizationEngine:
    """Движок локализации на основе обученного энкодера."""
    
    def __init__(self, encoder: ContrastiveGPREncoder, reference_map: Dict):
        self.encoder = encoder
        self.ref_vectors = reference_map['vectors'] if reference_map else None
        self.ref_positions = reference_map['positions'] if reference_map else None
    
    def localize(self, bscan_window: np.ndarray, k: int = 5) -> Tuple[Tuple[float, float], float]:
        """Локализация окна."""
        self.encoder.eval()
        
        import torch
        
        # Приводим к правильному формату
        if bscan_window.ndim == 2:
            tensor = torch.FloatTensor(bscan_window).unsqueeze(0).unsqueeze(0)
        elif bscan_window.ndim == 3 and bscan_window.shape[-1] == 1:
            tensor = torch.FloatTensor(bscan_window.squeeze(-1)).unsqueeze(0).unsqueeze(0)
        elif bscan_window.ndim == 3:
            tensor = torch.FloatTensor(bscan_window).unsqueeze(0)
        elif bscan_window.ndim == 4:
            tensor = torch.FloatTensor(bscan_window)
        else:
            raise ValueError(f"Unexpected window shape: {bscan_window.shape}")
        
        with torch.no_grad():
            query = self.encoder(tensor).cpu().numpy()
        
        # Поиск ближайших соседей
        similarities = np.dot(self.ref_vectors, query.T).flatten()
        top_k_idx = np.argsort(similarities)[-k:][::-1]
        
        # Взвешенное среднее координат
        weights = similarities[top_k_idx]
        weights = np.exp(weights / 0.1)
        weights = weights / weights.sum()
        
        estimated_pos = np.sum(self.ref_positions[top_k_idx] * weights[:, np.newaxis], axis=0)
        confidence = weights.max()
        
        return (float(estimated_pos[0]), float(estimated_pos[1])), float(confidence)
    
    def build_reference_map(self, trainer: GeoContrastiveTrainer, session, window_size=128, stride=64):
        """Построение эталонной карты."""
        from preprocessing import PreprocessingPipeline
        from base import GPRConfig
        from autoencoder import SlidingWindowExtractor
        
        preprocessor = PreprocessingPipeline(GPRConfig())
        processed = preprocessor.process(session.gpr.measurements)
        
        extractor = SlidingWindowExtractor(window_size, stride)
        windows = extractor.extract(processed)
        
        vectors = []
        positions = []
        
        for start_idx, end_idx, window in windows:
            # Получаем координаты из тахеометра
            window_times = session.gpr.times[start_idx:end_idx]
            gt_positions = []
            for t in window_times:
                try:
                    pos = session.total_station.get_position_at_time(t)
                    gt_positions.append(pos[:2])
                except:
                    continue
            
            if len(gt_positions) > 0:
                mean_pos = np.mean(gt_positions, axis=0)
            else:
                continue
            
            # Кодируем окно
            latent = trainer.encode(window)
            vectors.append(latent.flatten())
            positions.append(mean_pos)
        
        self.ref_vectors = np.array(vectors)
        self.ref_positions = np.array(positions)
        
        # Нормализация векторов
        self.ref_vectors = self.ref_vectors / (np.linalg.norm(self.ref_vectors, axis=1, keepdims=True) + 1e-8)
        
        return {'vectors': self.ref_vectors, 'positions': self.ref_positions}


class SlidingWindowExtractor:
    def __init__(self, window_size: int = 128, stride: int = 64):
        self.window_size = window_size
        self.stride = stride
    
    def extract(self, bscan: np.ndarray):
        """Извлекает окна из B-скана."""
        n_samples, n_traces = bscan.shape
        windows = []
        
        start = 0
        while start + self.window_size <= n_traces:
            end = start + self.window_size
            window = bscan[:, start:end]
            windows.append((start, end, self._normalize(window)))
            start += self.stride
        
        if start < n_traces:
            end = n_traces
            start = max(0, end - self.window_size)
            window = bscan[:, start:end]
            if window.shape[1] < self.window_size:
                pad_width = self.window_size - window.shape[1]
                window = np.pad(window, ((0, 0), (0, pad_width)), mode='edge')
            windows.append((start, end, self._normalize(window)))
        
        return windows
    
    def _normalize(self, window: np.ndarray) -> np.ndarray:
        mean = window.mean()
        std = window.std() + 1e-8
        normalized = (window - mean) / std
        normalized = np.clip(normalized / 3, -1, 1)
        return np.tanh(normalized)