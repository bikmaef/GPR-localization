# debug_alignment.py
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Загрузите результаты
with open('./results/localization_results.pkl', 'rb') as f:
    results = pickle.load(f)

# Загрузите GT
gt_data = np.genfromtxt('./training_data/ts_meas.csv', delimiter=',', skip_header=1)
gt_times = gt_data[:, 0]
gt_positions = gt_data[:, 1:3]

# Выведите информацию
print(f"Results: {len(results)} windows")
print(f"GT: {len(gt_times)} points")

# Проверьте, есть ли временные метки в результатах
if hasattr(results[0], 'timestamp') and results[0].timestamp:
    print("Timestamps found in results!")
    times = [r.timestamp for r in results]
    print(f"Time range: {min(times):.2f} - {max(times):.2f}")
    print(f"GT time range: {gt_times.min():.2f} - {gt_times.max():.2f}")
else:
    print("No timestamps in results - visualization errors are meaningless!")

# Визуализация траектории
plt.figure(figsize=(10, 8))
x_est = [r.position.x for r in results]
y_est = [r.position.y for r in results]
plt.plot(x_est, y_est, 'b-', label='Estimated', alpha=0.7)
plt.plot(gt_positions[:, 0], gt_positions[:, 1], 'r-', label='Ground Truth', alpha=0.5, linewidth=0.5)
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('Trajectory Comparison')
plt.legend()
plt.axis('equal')
plt.savefig('trajectory_comparison.png', dpi=150)
plt.show()