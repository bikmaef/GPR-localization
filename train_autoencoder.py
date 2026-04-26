#!/usr/bin/env python3
import numpy as np
from autoencoder import ConvAutoencoder, AutoencoderConfig
from pipeline import IntegratedGPRPipeline
from base import GPRConfig

# Конфигурация - ПРАВИЛЬНАЯ размерность!
gpr_config = GPRConfig()
ae_config = AutoencoderConfig(
    input_shape=(201, 128),  # depth=201, traces=128
    latent_dim=128,
    use_1d_encoder=True,
    hidden_dims = lambda: [256, 128, 64],
    kernel_size = 3,
    dropout_rate=0.1,
    learning_rate=0.0005
)

# Загрузка данных
pipeline = IntegratedGPRPipeline()
pipeline.initialize(gpr_config, ae_config)

session = pipeline.load_data('./training_data')
processed = pipeline.preprocessor.process(session.gpr.measurements)

from autoencoder import SlidingWindowExtractor
extractor = SlidingWindowExtractor(128, 64)
windows = extractor.extract(processed)

training_data = pipeline._prepare_training_data(windows)
print(f"Training data: {training_data.shape}")

# Обучение
autoencoder = pipeline.autoencoder
history = autoencoder.fit(training_data, epochs=200, batch_size=32)

# Сохранение
autoencoder.save('./models/map_new/autoencoder')
print("✅ Training complete!")