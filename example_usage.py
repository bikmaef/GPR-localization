# ============================================
# example_usage.py - Пример использования API
# ============================================

"""
Пример использования GPR Pipeline API
"""

import numpy as np
from base import GPRConfig, GeoPoint
from data_structures import GPRMeasurements, IMUData, OdometryData, TotalStationData, GPRSession
from autoencoder import AutoencoderConfig, ConvAutoencoder, SlidingWindowExtractor
from preprocessing import PreprocessingPipeline
from mapping import MapConfig, ReferenceMap
from localization import LocalizationConfig, LocalizationMode, LocalizationEngine
from pipeline import IntegratedGPRPipeline


def example_1_basic_preprocessing():
    """Пример 1: Базовая предобработка данных."""
    print("Example 1: Basic Preprocessing")
    print("-" * 40)
    
    # Создание тестовых данных
    np.random.seed(42)
    n_samples = 512
    n_traces = 1000
    
    # Синтетический B-скан с шумом
    bscan = np.sin(np.linspace(0, 4*np.pi, n_samples))[:, None] * \
            np.ones((1, n_traces)) + \
            0.1 * np.random.randn(n_samples, n_traces)
    
    # Конфигурация
    config = GPRConfig(
        dewow_degree=3,
        fir_num_taps=51,
        fir_min_freq=100e6,
        fir_max_freq=500e6,
        fir_sampling_freq=1e9,
        use_wavelet=True
    )
    
    # Конвейер
    pipeline = PreprocessingPipeline(config)
    processed = pipeline.process(bscan)
    
    print(f"Input shape: {bscan.shape}")
    print(f"Output shape: {processed.shape}")
    print(f"Statistics: {pipeline.get_statistics()[0]}")
    print()


def example_2_autoencoder():
    """Пример 2: Обучение автоэнкодера."""
    print("Example 2: Autoencoder Training")
    print("-" * 40)
    
    # Создание синтетических данных
    np.random.seed(42)
    n_samples = 100
    
    # Генерация случайных B-сканов
    data = []
    for _ in range(n_samples):
        bscan = np.random.randn(128, 128)
        bscan = bscan[..., np.newaxis]
        data.append(bscan)
    
    data = np.array(data)
    
    # Конфигурация
    config = AutoencoderConfig(
        input_shape=(128, 128),
        latent_dim=16,
        encoder_filters=[16, 32],
        decoder_filters=[32, 16],
        use_batch_norm=True,
        dropout_rate=0.1
    )
    
    # Создание и обучение
    autoencoder = ConvAutoencoder(config)
    
    print(f"Training on {len(data)} samples...")
    # В реальном сценарии: history = autoencoder.fit(data, epochs=10)
    print("Model created successfully")
    
    # Тестирование кодирования
    test_sample = data[0:1]
    latent = autoencoder.encode(test_sample)
    print(f"Latent shape: {latent.shape}")
    print()


def example_3_map_building():
    """Пример 3: Построение эталонной карты."""
    print("Example 3: Map Building")
    print("-" * 40)
    
    # Создание случайных дескрипторов
    np.random.seed(42)
    n_descriptors = 50
    latent_dim = 32
    
    vectors = np.random.randn(n_descriptors, latent_dim).astype('float32')
    positions = np.random.randn(n_descriptors, 2) * 10  # 10x10 meters area
    window_indices = [(i*10, (i+1)*10) for i in range(n_descriptors)]
    
    # Карта
    map_config = MapConfig(
        use_faiss=False,  # Используем brute force для примера
        metric="euclidean"
    )
    
    ref_map = ReferenceMap(latent_dim, map_config)
    ref_map.add_batch(vectors, positions, window_indices)
    ref_map.build_index()
    
    # Запрос
    query = np.random.randn(latent_dim).astype('float32')
    results = ref_map.query(query, k=5)
    
    print(f"Added {n_descriptors} descriptors")
    print(f"Query returned {len(results)} neighbors")
    print(f"Best match distance: {results[0][1]:.4f}")
    
    # Самотестирование
    stats = ref_map.self_test(k=3)
    print(f"Self-test correlation: {stats['correlation']:.4f}")
    print()


def example_4_localization():
    """Пример 4: Локализация."""
    print("Example 4: Localization")
    print("-" * 40)
    
    # Создание карты
    np.random.seed(42)
    n_descriptors = 100
    latent_dim = 32
    
    vectors = np.random.randn(n_descriptors, latent_dim).astype('float32')
    positions = np.cumsum(np.random.randn(n_descriptors, 2) * 0.5, axis=0)
    window_indices = [(i*10, (i+1)*10) for i in range(n_descriptors)]
    
    ref_map = ReferenceMap(latent_dim, MapConfig(use_faiss=False))
    ref_map.add_batch(vectors, positions, window_indices)
    ref_map.build_index()
    
    # Движок локализации
    loc_config = LocalizationConfig(
        mode=LocalizationMode.KNN_WEIGHTED,
        k_neighbors=5
    )
    
    engine = LocalizationEngine(ref_map, loc_config)
    
    # Тестовая локализация
    test_window = np.random.randn(128, 128)
    
    # Mock autoencoder
    class MockAE:
        def encode(self, x):
            return np.random.randn(1, latent_dim).astype('float32')
    
    mock_ae = MockAE()
    result = engine.localize(test_window, mock_ae)
    
    print(f"Estimated position: ({result.position.x:.2f}, {result.position.y:.2f})")
    print(f"Confidence: {result.confidence:.3f}")
    print(f"Method: {result.method}")
    print()


def example_5_full_pipeline():
    """Пример 5: Полный конвейер."""
    print("Example 5: Full Pipeline")
    print("-" * 40)
    
    # Инициализация
    gpr_config = GPRConfig()
    ae_config = AutoencoderConfig(latent_dim=16)
    map_config = MapConfig(use_faiss=False)
    
    pipeline = IntegratedGPRPipeline()
    pipeline.initialize(gpr_config, ae_config, map_config)
    
    # Создание синтетической сессии
    n_traces = 500
    n_samples = 256
    
    gpr = GPRMeasurements(
        times=np.linspace(0, 10, n_traces),
        measurements=np.random.randn(n_samples, n_traces),
        ranges=np.linspace(0, 100, n_traces)
    )
    
    odom = OdometryData(
        times=np.linspace(0, 10, n_traces),
        distances=np.linspace(0, 100, n_traces)
    )
    
    imu = IMUData(
        times=np.linspace(0, 10, n_traces),
        accel=np.random.randn(3, n_traces),
        gyro=np.random.randn(3, n_traces)
    )
    
    ts = TotalStationData(
        times=np.linspace(0, 10, n_traces),
        positions=np.cumsum(np.random.randn(3, n_traces) * 0.1, axis=1)
    )
    
    session = GPRSession(gpr=gpr, odom=odom, imu=imu, total_station=ts)
    
    # Построение карты (упрощенно)
    print("Processing B-scan...")
    processed = pipeline.preprocessor.process(session.gpr.measurements)
    print(f"Processed shape: {processed.shape}")
    
    # Извлечение окон
    extractor = SlidingWindowExtractor(window_size=128, stride=64)
    windows = extractor.extract(processed)
    print(f"Extracted {len(windows)} windows")
    
    print("Pipeline test complete!")
    print()


if __name__ == '__main__':
    print("=" * 60)
    print("GPR Pipeline Examples")
    print("=" * 60)
    print()
    
    example_1_basic_preprocessing()
    example_2_autoencoder()
    example_3_map_building()
    example_4_localization()
    example_5_full_pipeline()
    
    print("=" * 60)
    print("All examples completed!")
