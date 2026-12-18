# my-research

ML-проект со структурой на основе [cookiecutter-data-science](https://cookiecutter-data-science.drivendata.org/):
менеджер зависимостей — [uv](https://docs.astral.sh/uv/), конфиги экспериментов — [Hydra](https://hydra.cc/),
данные версионируются через [DVC](https://dvc.org/).

**Задача:** по данным, известным до вылета, предсказать задержку вылета рейса более чем на 15 минут
([Flight Delay Dataset 2019–2023](https://www.kaggle.com/datasets/patrickzel/flight-delay-dataset-2018-2023)).
Основная метрика — ROC-AUC, валидация по времени. EDA и бейзлайн на LogReg — `notebooks/01_eda.ipynb`.

## Результаты
В `RESULTS.md`; план экспериментов 3M → 30M — в `EXPERIMENT_PLAN.md`.

## Быстрый старт

```bash
uv sync                                                                     # создать .venv и установить зависимости
uv run jupyter lab notebooks/                                               # EDA и визуализация
uv run scripts/train.py                                                     # обучение: по дефолту full + logreg
uv run scripts/train.py model=lgbm                                          # LightGBM на полном наборе (с лагами)
uv run scripts/train.py model=lgbm tuning.enabled=true tuning.n_trials=20   # + подбор гиперпараметров optuna по F2
uv run scripts/train.py features=baseline model=logreg                      # бейзлайн из EDA
uv run scripts/evaluate.py model=lgbm                                       # финальная оценка на test
uv run scripts/smoke_models.py                                              # смок: все модели × наборы признаков
```

> Скрипты запускайте из корня репозитория: пути в конфигах относительные.
> Чекпоинт, метрики и разрешённый конфиг прогона — в `outputs/<эксперимент>/`.

Подбор гиперпараметров: критерий, ранняя остановка, потолок итераций и возобновление — секция `tuning` в `configs/config.yaml`. Исследование сохраняется в `outputs/<эксперимент>/study.db` и продолжается при перезапуске с тем же `experiment.name`; дефолтные параметры стоят первым триалом. Чтобы гонять несколько моделей параллельно на одной машине, задайте `compute.n_threads=4` каждой: иначе каждый процесс захватывает все ядра.

## Схема эксперимента

1. **test-период** (всё с `data.test_split_date`) трогается один раз — в `evaluate.py`.
2. Признаки строятся на всём фрейме: преобразования не обучаются на данных,
   лаги используют только прошлое каждого рейса, собственный вылет (в т.ч.
   ранний) из своей истории исключён — утечки нет.
3. Внутри train-периода — expanding window по полугодиям (`validation.*` в конфиге).
4. Порог подбирается на out-of-fold прогнозах политикой из `threshold.policy`
   (дефолт `f2`): FN — пропущенная задержка — дороже FP, см. `my_research/metrics.py`
   и `EXPERIMENT_PLAN.md`; финальная модель учится на всём train.
5. `scripts/evaluate.py` — итоговая оценка на test с порогом из валидации.

## Структура

```
my-research/
├── pyproject.toml          # зависимости (uv)
├── configs/                # конфиги экспериментов (Hydra): группы data / features / model
│   ├── features/           #   baseline (из EDA) | full (все до-вылетные признаки)
│   ├── model/              #   logreg | lgbm (гиперпараметры)
│   └── data/               #   путь к данным, порог таргета, временной сплит
├── data/                   # в .gitignore, версионируется через DVC
│   ├── raw/                #   flights_sample_3m.csv, full_30m.csv, dictionary.html
│   ├── interim/            #   промежуточные артефакты
│   └── processed/          #   готовые к обучению
├── notebooks/              # только исследование и визуализация
│   └── 01_eda.ipynb        #   EDA + бейзлайн на LogReg
├── src/my_research/        # основной код как пакет (editable install)
│   ├── data/               #   flights.py: загрузка, отсечение утечек, таргет
│   ├── features/           #   build: полный набор признаков до вылета; lags (история задержек); temporal, route, cyclical, baseline
│   ├── models/             #   архитектуры / обёртки
│   ├── training/           #   train loop, лоссы, метрики
│   ├── evaluation/         #   метрики, отчёты
│   └── utils/              #   repro: set_seed
├── scripts/                # train.py, evaluate.py — точки входа на Hydra-конфигах
├── tests/
└── outputs/                # чекпоинты, отчёты, hydra-логи (в .gitignore)
```

## Данные и DVC

Директории `data/*` игнорируются git-ом; тяжёлые данные версионируются DVC.
В `data/raw` лежат `flights_sample_3m.csv` (3M строк), `full_30m.csv` (полные данные) и `dictionary.html`.

Получение датасетов:
- [Семпл (3m)](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023)
- [Полный датасет (30m)](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023/versions/6)

```bash
uv run dvc add data/raw
uv run dvc push
```

## Эксперименты (MLflow)

Каждый `scripts/train.py` и `scripts/evaluate.py` пишет прогон в MLflow:
параметры (весь резолвнутый конфиг), метрики и артефакты (`model.joblib`, `metrics.json`, `config.yaml`). Хранится в sqlite в `outputs/mlflow.db`, артефакты —
в `outputs/mlartifacts/`.

```bash
uv run mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
```

## Ноутбуки

```bash
uv run jupyter lab notebooks/
```

## Зависимости

```bash
uv add <pkg>             # добавить в основные
uv add --group dev <pkg> # добавить в dev-группу
uv lock && uv sync       # обновить lock-файл и окружение
```