#!/usr/bin/env python3
"""
Анализ и визуализация оцененной траектории
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d


def load_results(results_path):
    """Загрузка результатов локализации."""
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    return results


def load_ground_truth(gt_path):
    """Загрузка ground truth из CSV."""
    data = np.genfromtxt(gt_path, delimiter=',', skip_header=1)
    times = data[:, 0].astype(float)
    positions = data[:, 1:3].astype(float)  # X, Y
    return times, positions


def analyze_trajectories(results, gt_times, gt_positions, output_dir='.'):
    """Анализ и визуализация траекторий."""
    
    # Извлечение данных из результатов
    n_results = len(results)
    x_est = np.array([r.position.x for r in results])
    y_est = np.array([r.position.y for r in results])
    conf = np.array([r.confidence for r in results])
    times_res = np.array([r.timestamp for r in results if r.timestamp is not None])
    
    # Сопоставление с ground truth по времени
    errors = []
    gt_matched_x = []
    gt_matched_y = []
    
    for i, t in enumerate(times_res):
        # Находим ближайшую GT позицию
        idx = np.argmin(np.abs(gt_times - t))
        gt_x = gt_positions[idx, 0]
        gt_y = gt_positions[idx, 1]
        gt_matched_x.append(gt_x)
        gt_matched_y.append(gt_y)
        
        error = np.sqrt((x_est[i] - gt_x)**2 + (y_est[i] - gt_y)**2)
        errors.append(error)
    
    errors = np.array(errors)
    gt_matched_x = np.array(gt_matched_x)
    gt_matched_y = np.array(gt_matched_y)
    
    # Сохранение оцененной траектории в файл
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Сохраняем как CSV
    trajectory_data = np.column_stack([
        times_res,
        x_est,
        y_est,
        conf,
        gt_matched_x,
        gt_matched_y,
        errors
    ])
    
    header = "timestamp,estimated_x,estimated_y,confidence,gt_x,gt_y,error_m"
    np.savetxt(output_path / 'estimated_trajectory.csv', trajectory_data, 
               delimiter=',', header=header, comments='')
    print(f"✅ Estimated trajectory saved to {output_path / 'estimated_trajectory.csv'}")
    
    # Сохраняем как JSON
    import json
    trajectory_json = {
        'timestamp': times_res.tolist(),
        'estimated_x': x_est.tolist(),
        'estimated_y': y_est.tolist(),
        'confidence': conf.tolist(),
        'ground_truth_x': gt_matched_x.tolist(),
        'ground_truth_y': gt_matched_y.tolist(),
        'errors_m': errors.tolist(),
        'statistics': {
            'mean_error_m': float(np.mean(errors)),
            'median_error_m': float(np.median(errors)),
            'std_error_m': float(np.std(errors)),
            'rmse_m': float(np.sqrt(np.mean(errors**2))),
            'min_error_m': float(np.min(errors)),
            'max_error_m': float(np.max(errors)),
            'percentile_95_m': float(np.percentile(errors, 95)),
            'percentile_99_m': float(np.percentile(errors, 99)),
            'mean_confidence': float(np.mean(conf))
        }
    }
    
    with open(output_path / 'estimated_trajectory.json', 'w') as f:
        json.dump(trajectory_json, f, indent=2)
    print(f"✅ Estimated trajectory saved to {output_path / 'estimated_trajectory.json'}")
    
    # Создание визуализаций
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Траектории (оцененная vs GT)
    ax = axes[0, 0]
    ax.plot(gt_positions[:, 0], gt_positions[:, 1], 'b-', linewidth=2, alpha=0.5, label='Ground Truth')
    ax.plot(x_est, y_est, 'r-', linewidth=1.5, alpha=0.7, label='Estimated')
    scatter = ax.scatter(x_est, y_est, c=conf, cmap='RdYlGn', s=30, alpha=0.8)
    ax.set_xlabel('X (м)')
    ax.set_ylabel('Y (м)')
    ax.set_title('Траектории: Оцененная vs Ground Truth')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.colorbar(scatter, ax=ax, label='Confidence')
    
    # 2. Ошибка по времени
    ax = axes[0, 1]
    ax.plot(times_res, errors, 'r-', linewidth=1.5)
    ax.fill_between(times_res, 0, errors, alpha=0.3, color='red')
    ax.axhline(y=np.mean(errors), color='b', linestyle='--', label=f'Mean: {np.mean(errors):.2f}m')
    ax.axhline(y=np.median(errors), color='g', linestyle='--', label=f'Median: {np.median(errors):.2f}m')
    ax.set_xlabel('Время (с)')
    ax.set_ylabel('Ошибка (м)')
    ax.set_title('Ошибка локализации по времени')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Гистограмма ошибок
    ax = axes[0, 2]
    bins = np.linspace(0, max(errors), 30)
    ax.hist(errors, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(x=np.mean(errors), color='r', linestyle='--', label=f'Mean: {np.mean(errors):.2f}m')
    ax.axvline(x=np.median(errors), color='g', linestyle='--', label=f'Median: {np.median(errors):.2f}m')
    ax.set_xlabel('Ошибка (м)')
    ax.set_ylabel('Частота')
    ax.set_title('Распределение ошибок локализации')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. X координата по времени
    ax = axes[1, 0]
    ax.plot(gt_times, gt_positions[:, 0], 'b-', linewidth=1, alpha=0.5, label='GT X')
    ax.plot(times_res, x_est, 'r-', linewidth=1.5, alpha=0.7, label='Estimated X')
    ax.set_xlabel('Время (с)')
    ax.set_ylabel('X (м)')
    ax.set_title('X координата vs Время')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 5. Y координата по времени
    ax = axes[1, 1]
    ax.plot(gt_times, gt_positions[:, 1], 'b-', linewidth=1, alpha=0.5, label='GT Y')
    ax.plot(times_res, y_est, 'r-', linewidth=1.5, alpha=0.7, label='Estimated Y')
    ax.set_xlabel('Время (с)')
    ax.set_ylabel('Y (м)')
    ax.set_title('Y координата vs Время')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Анализ ошибок на поворотах
    ax = axes[1, 2]
    
    # Вычисляем углы поворота (только для внутренних точек)
    angles = []
    error_at_angle = []
    
    for i in range(1, len(x_est) - 1):
        v1 = np.array([x_est[i] - x_est[i-1], y_est[i] - y_est[i-1]])
        v2 = np.array([x_est[i+1] - x_est[i], y_est[i+1] - y_est[i]])
        
        if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            angles.append(angle)
            error_at_angle.append(errors[i])  # ошибка в той же точке
        else:
            angles.append(0.0)
            error_at_angle.append(errors[i])
    
    angles = np.array(angles)
    error_at_angle = np.array(error_at_angle)
    
    # График ошибки vs угол
    ax.scatter(angles, error_at_angle, alpha=0.5, c=error_at_angle, cmap='RdYlGn_r')
    ax.set_xlabel('Угол поворота (градусы)')
    ax.set_ylabel('Ошибка (м)')
    ax.set_title('Зависимость ошибки от угла поворота')
    ax.grid(True, alpha=0.3)
    
    # Линия тренда
    if len(angles) > 2:
        # Группируем по углам для более чистой линии тренда
        bins = np.arange(0, 180, 10)
        angle_binned = []
        error_binned = []
        
        for b in bins:
            mask = (angles >= b) & (angles < b + 10)
            if np.any(mask):
                angle_binned.append(b + 5)
                error_binned.append(np.median(error_at_angle[mask]))
        
        if len(angle_binned) > 2:
            z = np.polyfit(angle_binned, error_binned, 1)
            p = np.poly1d(z)
            ax.plot(angle_binned, p(angle_binned), 'r--', linewidth=2,
                   label=f'Тренд: {z[0]:.3f}° + {z[1]:.2f} м')
            ax.legend()
    
    # Добавляем статистику по углам
    low_angle = angles[angles < 15]
    high_angle = angles[angles >= 15]
    
    if len(low_angle) > 0 and len(high_angle) > 0:
        error_low = np.mean([error_at_angle[i] for i in range(len(angles)) if angles[i] < 15])
        error_high = np.mean([error_at_angle[i] for i in range(len(angles)) if angles[i] >= 15])
        
        ax.text(0.05, 0.95, f'Ошибка на прямых: {error_low:.3f} м\nОшибка на поворотах: {error_high:.3f} м',
               transform=ax.transAxes, fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path / 'trajectory_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Вывод статистики
    print("\n" + "="*70)
    print("📊 СТАТИСТИКА ЛОКАЛИЗАЦИИ")
    print("="*70)
    print(f"Количество окон:           {n_results}")
    print(f"Средняя ошибка:            {np.mean(errors):.3f} м")
    print(f"Медианная ошибка:          {np.median(errors):.3f} м")
    print(f"Стандартное отклонение:     {np.std(errors):.3f} м")
    print(f"RMSE:                      {np.sqrt(np.mean(errors**2)):.3f} м")
    print(f"Минимальная ошибка:        {np.min(errors):.3f} м")
    print(f"Максимальная ошибка:       {np.max(errors):.3f} м")
    print(f"95-й процентиль:           {np.percentile(errors, 95):.3f} м")
    print(f"99-й процентиль:           {np.percentile(errors, 99):.3f} м")
    print(f"Средняя уверенность:       {np.mean(conf):.3f}")
    
    if np.std(conf) > 0 and np.std(errors) > 0:
        corr = np.corrcoef(conf, errors)[0, 1]
        print(f"Корреляция confidence-error: {corr:.3f}")
    
    # Анализ поворотов
    if len(angles) > 0:
        print("\n" + "="*70)
        print("📐 АНАЛИЗ ПОВОРОТОВ")
        print("="*70)
        print(f"Средний угол поворота:     {np.mean(angles):.1f}°")
        print(f"Максимальный угол:         {np.max(angles):.1f}°")
        print(f"Ошибка на прямых (<15°):   {error_low:.3f} м" if len(low_angle) > 0 else "Нет прямых участков")
        print(f"Ошибка на поворотах (≥15°): {error_high:.3f} м" if len(high_angle) > 0 else "Нет поворотов")
    
    print("\n" + "="*70)
    print("📁 СОХРАНЕННЫЕ ФАЙЛЫ")
    print("="*70)
    print(f"  - {output_path / 'estimated_trajectory.csv'}")
    print(f"  - {output_path / 'estimated_trajectory.json'}")
    print(f"  - {output_path / 'trajectory_analysis.png'}")
    
    return trajectory_json


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Анализ траектории локализации')
    parser.add_argument('--results-path', type=str, required=True,
                       help='Path to results pickle file')
    parser.add_argument('--gt-path', type=str, required=True,
                       help='Path to ground truth CSV file')
    parser.add_argument('--output', type=str, default='.',
                       help='Output directory for plots and data')
    
    args = parser.parse_args()
    
    # Загрузка данных
    print("Loading results...")
    results = load_results(args.results_path)
    print(f"Loaded {len(results)} localization results")
    
    print("Loading ground truth...")
    gt_times, gt_positions = load_ground_truth(args.gt_path)
    print(f"Loaded {len(gt_times)} ground truth points")
    
    # Анализ
    analyze_trajectories(results, gt_times, gt_positions, args.output)


if __name__ == '__main__':
    main()