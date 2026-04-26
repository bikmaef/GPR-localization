#!/usr/bin/env python3
"""
Отдельный скрипт для визуализации результатов локализации
"""

import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_ground_truth_from_csv(csv_path):
    """Загрузить ground truth из CSV файла тахеометра."""
    print(f"Loading ground truth from {csv_path}")
    
    try:
        data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        
        if data.ndim == 1:
            data = data.reshape(1, -1)
        
        times = data[:, 0].astype(float)
        
        if data.shape[1] >= 4:
            positions = data[:, 1:4].astype(float)
        elif data.shape[1] >= 3:
            positions = np.zeros((len(data), 3))
            positions[:, 0] = data[:, 1]
            positions[:, 1] = data[:, 2]
        else:
            raise ValueError(f"Unexpected columns: {data.shape[1]}")
        
        print(f"Loaded {len(positions)} ground truth points")
        print(f"Time range: {times.min():.2f} - {times.max():.2f}")
        print(f"Position range: X=[{positions[:,0].min():.2f}, {positions[:,0].max():.2f}], "
              f"Y=[{positions[:,1].min():.2f}, {positions[:,1].max():.2f}]")
        
        return times, positions
        
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None, None


def visualize_results(results, times_gt=None, positions_gt=None, output_dir='.'):
    """Визуализация результатов локализации."""
    
    # Извлечение результатов
    x_est = np.array([r.position.x for r in results])
    y_est = np.array([r.position.y for r in results])
    conf = np.array([r.confidence for r in results])
    
    # Проверяем наличие временных меток в результатах
    has_timestamps = hasattr(results[0], 'timestamp') and results[0].timestamp is not None
    
    errors = None
    if has_timestamps and times_gt is not None and positions_gt is not None:
        print("\nComputing errors using timestamps...")
        times_res = np.array([r.timestamp for r in results])
        print(f"Result time range: {times_res.min():.2f} - {times_res.max():.2f}")
        
        errors = []
        matched_gt_positions = []
        
        for i, t in enumerate(times_res):
            # Находим ближайшую GT позицию по времени
            idx = np.argmin(np.abs(times_gt - t))
            gt_pos = positions_gt[idx]
            matched_gt_positions.append(gt_pos)
            
            error = np.sqrt((x_est[i] - gt_pos[0])**2 + (y_est[i] - gt_pos[1])**2)
            errors.append(error)
        
        errors = np.array(errors)
        matched_gt_positions = np.array(matched_gt_positions)
        
        print(f"Errors computed: mean={np.mean(errors):.3f}m, std={np.std(errors):.3f}m")
        
    else:
        print("\n⚠️ No timestamps in results or no ground truth available")
        if not has_timestamps:
            print("   Results missing timestamp field")
        if times_gt is None:
            print("   Ground truth times not loaded")
        matched_gt_positions = None
    
    # Создание фигуры
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Траектория с цветом по уверенности
    scatter = axes[0,0].scatter(x_est, y_est, c=conf, cmap='RdYlGn', s=30, alpha=0.7)
    axes[0,0].plot(x_est, y_est, 'k-', alpha=0.3, linewidth=0.5)
    
    # Добавляем ground truth если есть
    if matched_gt_positions is not None:
        axes[0,0].plot(matched_gt_positions[:, 0], matched_gt_positions[:, 1], 
                      'b--', alpha=0.5, linewidth=1, label='Ground Truth')
        axes[0,0].scatter(matched_gt_positions[:, 0], matched_gt_positions[:, 1], 
                         c='blue', s=10, alpha=0.3)
    
    axes[0,0].set_xlabel('X (м)')
    axes[0,0].set_ylabel('Y (м)')
    axes[0,0].set_title('Estimated vs Ground Truth Trajectory')
    axes[0,0].set_aspect('equal')
    axes[0,0].legend()
    plt.colorbar(scatter, ax=axes[0,0], label='Confidence')
    
    # 2. Ошибка по времени (индексу окна)
    if errors is not None and len(errors) > 0:
        axes[0,1].plot(errors, 'b-', linewidth=1)
        axes[0,1].fill_between(range(len(errors)), 0, errors, alpha=0.3)
        axes[0,1].axhline(y=np.mean(errors), color='r', linestyle='--', 
                         label=f'Mean: {np.mean(errors):.2f}m')
        axes[0,1].axhline(y=np.median(errors), color='g', linestyle='--', 
                         label=f'Median: {np.median(errors):.2f}m')
        axes[0,1].set_xlabel('Window Index')
        axes[0,1].set_ylabel('Error (m)')
        axes[0,1].set_title('Localization Error by Window')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
    else:
        axes[0,1].text(0.5, 0.5, 'No error data available\n(timestamps missing)', 
                      ha='center', va='center', transform=axes[0,1].transAxes)
        axes[0,1].set_title('Localization Error')
    
    # 3. Гистограмма ошибок
    if errors is not None and len(errors) > 0 and not np.all(errors == 0):
        axes[1,0].hist(errors, bins=min(30, len(errors)//3), edgecolor='black', alpha=0.7)
        axes[1,0].axvline(x=np.mean(errors), color='r', linestyle='--', 
                         label=f'Mean: {np.mean(errors):.2f}m')
        axes[1,0].axvline(x=np.median(errors), color='g', linestyle='--', 
                         label=f'Median: {np.median(errors):.2f}m')
        axes[1,0].set_xlabel('Error (m)')
        axes[1,0].set_ylabel('Frequency')
        axes[1,0].set_title('Error Distribution')
        axes[1,0].legend()
    else:
        axes[1,0].text(0.5, 0.5, 'No error data available', 
                      ha='center', va='center', transform=axes[1,0].transAxes)
        axes[1,0].set_title('Error Distribution')
    
    # 4. Уверенность vs Ошибка
    if errors is not None and len(errors) > 0 and not np.all(errors == 0):
        axes[1,1].scatter(conf[:len(errors)], errors, alpha=0.5, c=errors, cmap='RdYlGn_r')
        axes[1,1].set_xlabel('Confidence')
        axes[1,1].set_ylabel('Error (m)')
        axes[1,1].set_title('Confidence vs Error')
        axes[1,1].grid(True, alpha=0.3)
        
        if len(conf) > 1 and len(errors) > 1 and np.std(conf) > 0 and np.std(errors) > 0:
            corr = np.corrcoef(conf[:len(errors)], errors)[0,1]
            axes[1,1].text(0.05, 0.95, f'Correlation: {corr:.2f}', 
                          transform=axes[1,1].transAxes, fontsize=10,
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    else:
        axes[1,1].hist(conf, bins=20, edgecolor='black', alpha=0.7)
        axes[1,1].set_xlabel('Confidence')
        axes[1,1].set_ylabel('Frequency')
        axes[1,1].set_title('Confidence Distribution')
    
    plt.tight_layout()
    
    # Сохранение
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = output_path / 'localization_analysis.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Saved visualization to {save_path}")
    
    plt.show()
    
    # Вывод статистики
    if errors is not None and len(errors) > 0:
        print("\n" + "="*60)
        print("📊 VISUALIZATION STATISTICS")
        print("="*60)
        print(f"Mean error:      {np.mean(errors):.3f} m")
        print(f"Median error:    {np.median(errors):.3f} m")
        print(f"Std error:       {np.std(errors):.3f} m")
        print(f"RMSE:            {np.sqrt(np.mean(errors**2)):.3f} m")
        print(f"95th percentile: {np.percentile(errors, 95):.3f} m")
        print(f"99th percentile: {np.percentile(errors, 99):.3f} m")
        print(f"Min error:       {np.min(errors):.3f} m")
        print(f"Max error:       {np.max(errors):.3f} m")
        print(f"Mean confidence: {np.mean(conf):.3f}")
        
        if np.std(conf) > 0 and np.std(errors) > 0:
            corr = np.corrcoef(conf[:len(errors)], errors)[0,1]
            print(f"Correlation:     {corr:.3f}")
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='Visualize localization results')
    parser.add_argument('--results-path', type=str, required=True,
                       help='Path to results pickle file')
    parser.add_argument('--gt-path', type=str, default=None,
                       help='Path to ground truth file (CSV or directory with ts_meas.csv)')
    parser.add_argument('--output', type=str, default='.',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Загрузка результатов
    print(f"Loading results from {args.results_path}")
    with open(args.results_path, 'rb') as f:
        results = pickle.load(f)
    print(f"Loaded {len(results)} localization results")
    
    # Проверка наличия временных меток
    if len(results) > 0:
        has_ts = hasattr(results[0], 'timestamp') and results[0].timestamp is not None
        print(f"Results contain timestamps: {has_ts}")
        if has_ts:
            print(f"First timestamp: {results[0].timestamp}")
            print(f"Last timestamp: {results[-1].timestamp}")
    
    # Загрузка ground truth
    times_gt = None
    positions_gt = None
    
    if args.gt_path:
        gt_path = Path(args.gt_path)
        
        if gt_path.is_file():
            if gt_path.suffix == '.csv':
                times_gt, positions_gt = load_ground_truth_from_csv(gt_path)
        elif gt_path.is_dir():
            csv_file = gt_path / 'ts_meas.csv'
            if csv_file.exists():
                times_gt, positions_gt = load_ground_truth_from_csv(csv_file)
            else:
                print(f"No ts_meas.csv found in {gt_path}")
    
    # Визуализация
    visualize_results(results, times_gt, positions_gt, args.output)


if __name__ == '__main__':
    main()