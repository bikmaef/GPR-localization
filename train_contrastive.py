#!/usr/bin/env python3
import numpy as np
import torch
from torch.utils.data import DataLoader
from autoencoder import GeoContrastiveTrainer, ContrastiveConfig, GPRDataset
from pipeline import IntegratedGPRPipeline
from base import GPRConfig

def main():
    # Конфигурация
    gpr_config = GPRConfig(
        dewow_degree=3,
        fir_num_taps=51,
        fir_min_freq=200e6,
        fir_max_freq=850e6,
        fir_sampling_freq=5e9,
        use_wavelet=True
    )
    
    contrastive_config = ContrastiveConfig(
        input_shape=(201, 128),
        latent_dim=64,
        temperature=0.1,
        pos_margin=2.0,
        neg_margin=10.0,
        learning_rate=0.001
    )
    
    # Инициализация pipeline
    pipeline = IntegratedGPRPipeline()
    pipeline.initialize(gpr_config, contrastive_config)
    
    # Загрузка данных
    session = pipeline.load_data('./training_data')
    
    # Построение карты с контрастивным обучением
    ref_map = pipeline.build_map(
        session,
        window_size=128,
        stride=64,
        epochs=200,
        batch_size=32
    )
    
    # Сохранение
    pipeline.save_map('./models/contrastive_encoder', './models/contrastive_map.pkl')
    
    # Тест локализации
    results = pipeline.run_localization(
        session,
        window_size=128,
        stride=64,
        k_neighbors=5
    )
    
    # Сохранение результатов
    import pickle
    with open('./results/localization_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("✅ Complete!")

if __name__ == '__main__':
    main()