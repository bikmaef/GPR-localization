# ============================================
# README.md - Документация проекта
# ============================================

# GPR Localization System

Система локализации на основе георадарных данных (GPR) с использованием сверточных автоэнкодеров и методов поиска ближайших соседей.

## Архитектура

Сырые данные (CSV)
↓
DataLoader (GPR, IMU, Odometry, Total Station)
↓
Preprocessing Pipeline (Dewow → FIR → SEC → Wavelet)
↓
Sliding Window Extractor (128×128 окна)
↓
ConvAutoencoder (Encoder → Latent Vector)
↓
ReferenceMap (FAISS/Annoy индекс)
↓
LocalizationEngine (KNN/Temporal/Probabilistic)
↓
Trajectory Estimate


## Установка

```bash
# Клонирование репозитория
git clone <repo-url>
cd gpr-localization

# Создание виртуального окружения
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или: venv\Scripts\activate  # Windows

# Установка зависимостей
pip install -r requirements.txt

Этот проект представляет собой полную реализацию системы обработки GPR-данных согласно предоставленному документу. Код включает:

1. **Модульную архитектуру** - разделение на логические компоненты
2. **Обработку данных** - полный конвейер предобработки (Dewow, FIR, SEC, Wavelet)
3. **Глубокое обучение** - сверточный автоэнкодер для извлечения признаков
4. **Поиск похожих** - интеграция FAISS/Annoy для быстрого поиска
5. **Локализацию** - несколько стратегий (KNN, temporal filtering)
6. **CLI интерфейс** - удобный командный интерфейс
7. **Примеры использования** - демонстрация API

Для работы требуется Python 3.8+ и зависимости из `requirements.txt`.


gpr-localization/
├── base.py                 # Базовые абстракции и конфигурации
├── data_structures.py      # Структуры данных (dataclasses)
├── data_loader.py          # Загрузчик CSV-файлов
├── preprocessing.py        # Конвейер предобработки
├── autoencoder.py          # Сверточный автоэнкодер
├── mapping.py              # Построение эталонной карты (FAISS/Annoy)
├── localization.py         # Движок локализации
├── pipeline.py             # Интегрированный конвейер
├── main.py                 # CLI интерфейс
├── example_usage.py        # Примеры использования API
├── requirements.txt        # Зависимости
└── README.md              # Документация


Использование
1. Построение эталонной карты

python main.py build \
    --data-dir ./data/training \
    --output ./models/map_v1 \
    --window-size 128 \
    --stride 64
2. Локализация

python main.py localize \
    --data-dir ./data/test \
    --map-path ./models/map_v1 \
    --output ./results/run_1 \
    --mode knn \
    --k-neighbors 5
3. Визуализация

python main.py visualize \
    --results-path ./results/run_1/localization_results.pkl \
    --output ./plots
