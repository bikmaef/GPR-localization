# diagnose_autoencoder.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Добавьте пути к вашему проекту
sys.path.insert(0, str(Path(__file__).parent))

from autoencoder import ConvAutoencoder, AutoencoderConfig
from pipeline import IntegratedGPRPipeline
from base import GPRConfig
from mapping import MapConfig


def diagnose_autoencoder(model_path='./models/map1'):
    """Диагностика обученного автоэнкодера."""
    
    print("="*60)
    print("AUTOENCODER DIAGNOSTICS")
    print("="*60)
    
    # 1. Загрузка модели
    print("\n1. Loading autoencoder...")
    try:
        pipeline = IntegratedGPRPipeline()
        pipeline.load(model_path)
        autoencoder = pipeline.autoencoder
        print("✅ Autoencoder loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load: {e}")
        return
    
    # 2. Проверка параметров
    print(f"\n2. Model parameters:")
    print(f"   Latent dim: {autoencoder.config.latent_dim}")
    print(f"   Input shape: {autoencoder.config.input_shape}")
    print(f"   Device: {autoencoder.device}")
    
    # 3. Проверка весов
    print(f"\n3. Weights statistics:")
    total_params = 0
    for name, param in autoencoder.named_parameters():
        if param.requires_grad:
            params = param.numel()
            total_params += params
            if 'weight' in name:
                print(f"   {name}: shape={tuple(param.shape)}, "
                      f"mean={param.mean().item():.6f}, "
                      f"std={param.std().item():.6f}")
    
    print(f"   Total trainable parameters: {total_params:,}")
    
    # Проверка на неинициализированные веса
    for name, param in autoencoder.named_parameters():
        if param.std().item() < 1e-6:
            print(f"   ⚠️ WARNING: {name} has near-zero variance!")
    
    # 4. Тест на синтетических данных
    print("\n4. Testing on synthetic data...")
    autoencoder.eval()
    
    # Создаем тестовое окно
    test_window = np.random.randn(1, 128, 128).astype(np.float32)
    test_tensor = torch.FloatTensor(test_window).to(autoencoder.device)
    
    with torch.no_grad():
        # Получаем латентный вектор
        latent = autoencoder.encoder(test_tensor)
        print(f"   Latent vector shape: {latent.shape}")
        print(f"   Latent vector stats: mean={latent.mean().item():.4f}, "
              f"std={latent.std().item():.4f}")
        
        # Проверка реконструкции
        reconstructed = autoencoder(test_tensor)
        mse = torch.nn.functional.mse_loss(reconstructed, test_tensor)
        print(f"   Reconstruction MSE: {mse.item():.6f}")
        
        # Для хорошо обученного автоэнкодера MSE должен быть < 0.1
        if mse.item() > 0.5:
            print("   ⚠️ WARNING: High reconstruction error - model may not be trained!")
    
    # 5. Проверка вариации латентных векторов
    print("\n5. Testing latent space variation...")
    
    # Создаем несколько разных окон
    test_windows = []
    for i in range(10):
        # Немного изменяем окно
        window = np.random.randn(1, 128, 128).astype(np.float32) * (0.1 + i*0.1)
        test_windows.append(window)
    
    latents = []
    with torch.no_grad():
        for window in test_windows:
            tensor = torch.FloatTensor(window).to(autoencoder.device)
            latent = autoencoder.encoder(tensor)
            latents.append(latent.cpu().numpy().flatten())
    
    latents = np.array(latents)
    
    # Вычисляем попарные расстояния
    from scipy.spatial.distance import pdist, squareform
    distances = pdist(latents, 'euclidean')
    
    print(f"   Pairwise distances: mean={distances.mean():.4f}, "
          f"std={distances.std():.4f}")
    
    if distances.mean() < 0.1:
        print("   ⚠️ WARNING: Latent vectors are too similar - collapsing!")
    elif distances.mean() > 10:
        print("   ⚠️ WARNING: Latent vectors have extreme values!")
    else:
        print("   ✅ Latent space shows reasonable variation")
    
    # 6. Проверка структуры карты
    if hasattr(pipeline, 'reference_map') and pipeline.reference_map:
        print("\n6. Checking reference map...")
        
        if pipeline.reference_map._vectors is not None:
            vectors = pipeline.reference_map._vectors
            positions = pipeline.reference_map._positions
            
            print(f"   Number of descriptors: {len(vectors)}")
            print(f"   Descriptor shape: {vectors.shape}")
            print(f"   Descriptor stats: mean={vectors.mean():.4f}, "
                  f"std={vectors.std():.4f}")
            
            # Проверка соответствия размерности
            if vectors.shape[1] != autoencoder.config.latent_dim:
                print(f"   ❌ MISMATCH: Descriptor dim={vectors.shape[1]}, "
                      f"Model latent dim={autoencoder.config.latent_dim}")
            
            # Проверка, что дескрипторы не все одинаковые
            unique_ratios = []
            for i in range(min(10, vectors.shape[1])):
                unique = len(np.unique(vectors[:, i]))
                unique_ratios.append(unique / len(vectors))
            
            print(f"   Unique value ratio per dimension: mean={np.mean(unique_ratios):.3f}")
            if np.mean(unique_ratios) < 0.01:
                print("   ⚠️ WARNING: Descriptors have very few unique values!")
            
            # Проверка self-test
            print("\n   Running self-test...")
            stats = pipeline.reference_map.self_test(k=5)
            print(f"   Self-test results:")
            print(f"     Mean spatial distance: {stats['mean_spatial_distance']:.2f} m")
            print(f"     Correlation: {stats['correlation']:.3f}")
            
            if stats['correlation'] < 0.3:
                print("   ⚠️ WARNING: Poor correlation - descriptors don't reflect spatial structure!")
    
    return autoencoder, pipeline


def test_reconstruction_quality(model_path='./models/map1', sample_data_path=None):
    """Визуализация качества реконструкции автоэнкодера."""
    
    print("\n" + "="*60)
    print("RECONSTRUCTION QUALITY TEST")
    print("="*60)
    
    # Загрузка модели
    pipeline = IntegratedGPRPipeline()
    pipeline.load(model_path)
    autoencoder = pipeline.autoencoder
    
    # Загрузка реальных данных, если указаны
    if sample_data_path and Path(sample_data_path).exists():
        from data_loader import DataLoader
        from preprocessing import PreprocessingPipeline
        from autoencoder import SlidingWindowExtractor
        
        config = GPRConfig()
        preprocessor = PreprocessingPipeline(config)
        
        loader = DataLoader(sample_data_path)
        session = loader.load()
        
        processed = preprocessor.process(session.gpr.measurements)
        
        extractor = SlidingWindowExtractor(128, 64)
        windows = extractor.extract(processed)
        
        # Берем первое окно
        _, _, window = windows[0]
        if window.ndim == 2:
            window = window[np.newaxis, np.newaxis, ...]
        
        test_input = torch.FloatTensor(window).to(autoencoder.device)
        
        autoencoder.eval()
        with torch.no_grad():
            latent = autoencoder.encoder(test_input)
            reconstructed = autoencoder.decoder(latent)
        
        # Визуализация
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        original = test_input[0, 0].cpu().numpy()
        recon = reconstructed[0, 0].cpu().numpy()
        diff = np.abs(original - recon)
        
        axes[0].imshow(original, cmap='gray', aspect='auto')
        axes[0].set_title('Original B-scan')
        axes[0].set_xlabel('Traces')
        axes[0].set_ylabel('Depth')
        
        axes[1].imshow(recon, cmap='gray', aspect='auto')
        axes[1].set_title('Reconstructed')
        axes[1].set_xlabel('Traces')
        
        im = axes[2].imshow(diff, cmap='hot', aspect='auto')
        axes[2].set_title(f'Difference (MSE={np.mean(diff**2):.4f})')
        axes[2].set_xlabel('Traces')
        
        plt.colorbar(im, ax=axes[2])
        plt.tight_layout()
        plt.savefig('reconstruction_quality.png', dpi=150)
        plt.show()
        
        print(f"Reconstruction MSE: {np.mean(diff**2):.6f}")
        
        if np.mean(diff**2) > 0.1:
            print("⚠️ Poor reconstruction - autoencoder needs more training!")
        else:
            print("✅ Good reconstruction quality")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', default='./models/map1')
    parser.add_argument('--data-path', help='Path to sample data for reconstruction test')
    
    args = parser.parse_args()
    
    # Запуск диагностики
    autoencoder, pipeline = diagnose_autoencoder(args.model_path)
    
    if args.data_path:
        test_reconstruction_quality(args.model_path, args.data_path)