#!/usr/bin/env python3
"""
GPR Localization System - Main Entry Point

Этап 1: Построение эталонной карты
Этап 2: Локализация по карте
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

# Добавляем путь к модулям
sys.path.insert(0, str(Path(__file__).parent))

from base import GPRConfig
from autoencoder import ContrastiveConfig  # Изменено: вместо AutoencoderConfig
from mapping import MapConfig
from localization import LocalizationConfig, LocalizationMode
from pipeline import IntegratedGPRPipeline


def build_map_mode(args):
    """Режим построения карты."""
    print("=" * 60)
    print("GPR MAP BUILDING MODE (Contrastive Learning)")
    print("=" * 60)
    
    # Конфигурация GPR
    gpr_config = GPRConfig(
        dewow_degree=3,
        fir_num_taps=51,
        fir_min_freq=200e6,
        fir_max_freq=850e6,
        fir_sampling_freq=5e9,
        use_wavelet=True
    )
    
    # Конфигурация контрастивного обучения
    contrastive_config = ContrastiveConfig(
        input_shape=(201, 128),  # depth=201, traces=128
        latent_dim=64,
        temperature=0.1,
        pos_margin=2.0,   # Окна ближе 2м считаем похожими
        neg_margin=10.0,  # Окна дальше 10м считаем разными
        learning_rate=0.001
    )
    
    # Инициализация pipeline
    pipeline = IntegratedGPRPipeline()
    pipeline.initialize(gpr_config, contrastive_config)
    
    # Загрузка данных
    session = pipeline.load_data(args.data_dir)
    
    # Построение карты
    reference_map = pipeline.build_map(
        session,
        window_size=args.window_size,
        stride=args.stride,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    # Сохранение
    if args.output:
        pipeline.save_map(f"{args.output}/contrastive_encoder", f"{args.output}/contrastive_map.pkl")
        print(f"\nMap saved to: {args.output}")
    
    print("\nMap building complete!")
    return pipeline


def localize_mode(args):
    """Режим локализации."""
    print("=" * 60)
    print("GPR LOCALIZATION MODE")
    print("=" * 60)
    
    # Конфигурация GPR
    gpr_config = GPRConfig(
        dewow_degree=3,
        fir_num_taps=51,
        fir_min_freq=200e6,
        fir_max_freq=850e6,
        fir_sampling_freq=5e9,
        use_wavelet=True
    )
    
    # Конфигурация контрастивного обучения (должна совпадать с обучением)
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
    
    # Загрузка сохраненной карты
    if args.map_path:
        pipeline.load_map(f"{args.map_path}/contrastive_encoder", f"{args.map_path}/contrastive_map.pkl")
    else:
        print("Error: --map-path required for localization mode")
        sys.exit(1)
    
    # Загрузка данных для локализации
    session = pipeline.load_data(args.data_dir)
    
    # Запуск локализации
    results = pipeline.run_localization(
        session,
        window_size=args.window_size,
        stride=args.stride,
        k_neighbors=args.k_neighbors
    )
    
    # Сохранение результатов
    if args.output:
        import pickle
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        
        with open(f"{args.output}/localization_results.pkl", 'wb') as f:
            pickle.dump(results, f)
        print(f"\nResults saved to: {args.output}/localization_results.pkl")
    
    # Вывод статистики
    if results:
        confidences = [r.confidence for r in results]
        print(f"\nLocalization Statistics:")
        print(f"  Mean confidence: {sum(confidences)/len(confidences):.3f}")
        print(f"  Min confidence: {min(confidences):.3f}")
        print(f"  Max confidence: {max(confidences):.3f}")
    
    print("\nLocalization complete!")
    return results


def visualize_mode(args):
    """Режим визуализации."""
    print("=" * 60)
    print("GPR VISUALIZATION MODE")
    print("=" * 60)
    
    import pickle
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Загрузка результатов
    with open(args.results_path, 'rb') as f:
        results = pickle.load(f)
    
    # Извлечение траектории
    x = [r.position.x for r in results]
    y = [r.position.y for r in results]
    conf = [r.confidence for r in results]
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Траектория
    scatter = axes[0].scatter(x, y, c=conf, cmap='RdYlGn', s=20, alpha=0.6)
    axes[0].plot(x, y, 'k-', alpha=0.3, linewidth=0.5)
    axes[0].set_xlabel('X, м')
    axes[0].set_ylabel('Y, м')
    axes[0].set_title('Estimated Trajectory')
    axes[0].set_aspect('equal')
    plt.colorbar(scatter, ax=axes[0], label='Confidence')
    
    # Уверенность во времени
    axes[1].plot(conf, linewidth=1)
    axes[1].set_xlabel('Window Index')
    axes[1].set_ylabel('Confidence')
    axes[1].set_title('Localization Confidence')
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if args.output:
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(f"{args.output}/trajectory.png", dpi=300, bbox_inches='tight')
        print(f"Saved to: {args.output}/trajectory.png")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='GPR Localization System with Contrastive Learning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build reference map
  python main.py build --data-dir ./training_data --output ./models/map1 --window-size 128 --stride 64
  
  # Run localization
  python main.py localize --data-dir ./test_data --map-path ./models/map1 --output ./results --k-neighbors 5
  
  # Visualize results
  python main.py visualize --results-path ./results/localization_results.pkl --output ./plots
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Build command
    build_parser = subparsers.add_parser('build', help='Build reference map')
    build_parser.add_argument('--data-dir', required=True, help='Directory with CSV files')
    build_parser.add_argument('--output', default='./models/map1', help='Output path for saved model')
    build_parser.add_argument('--window-size', type=int, default=128, help='Window size (traces)')
    build_parser.add_argument('--stride', type=int, default=64, help='Stride')
    build_parser.add_argument('--epochs', type=int, default=200, help='Training epochs')
    build_parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    
    # Localize command
    loc_parser = subparsers.add_parser('localize', help='Run localization')
    loc_parser.add_argument('--data-dir', required=True, help='Directory with CSV files')
    loc_parser.add_argument('--map-path', required=True, help='Path to saved map directory')
    loc_parser.add_argument('--output', default='./results', help='Output directory for results')
    loc_parser.add_argument('--window-size', type=int, default=128, help='Window size')
    loc_parser.add_argument('--stride', type=int, default=64, help='Stride')
    loc_parser.add_argument('--k-neighbors', type=int, default=5, help='K for KNN')
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Visualize results')
    viz_parser.add_argument('--results-path', required=True, help='Path to results pickle')
    viz_parser.add_argument('--output', default='./plots', help='Output directory for plots')
    
    args = parser.parse_args()
    
    if args.command == 'build':
        build_map_mode(args)
    elif args.command == 'localize':
        localize_mode(args)
    elif args.command == 'visualize':
        visualize_mode(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()