# MVTec AD PaDiM на PyTorch

Итоговые конфигурации, метрики, анализ ошибок и инструкции собраны в [финальном отчёте](REPORT.md).

Самостоятельная реализация PaDiM для обнаружения и локализации аномалий в категориях MVTec AD `bottle` и `leather`. Используются frozen ResNet-18, multiscale-признаки, 100 случайных каналов и Mahalanobis distance. Итоговые конфигурации основаны на `layer1 + layer2`; проект включает CLI fit/evaluate/infer, калибровку порогов по `val_good`, W&B offline, анализ устойчивости по seed, notebook-демо и 26 автоматических тестов.

Для выбранных конфигураций Image AUROC составляет **0.9960** на `bottle` и **0.9976** на `leather`, Pixel AUROC — **0.9864** и **0.9950** соответственно. Эти значения относятся к MVTec test, который также использовался при сравнении экспериментов; подробности и ограничения приведены в отчёте.

## Окружение

Проект использует `.venv` внутри репозитория. Текущая проверенная конфигурация: Python 3.12, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu.

Для CPU на Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Данные

Текущая структура:

```text
data/
├── bottle/
│   ├── train/good/
│   ├── test/
│   └── ground_truth/
└── leather/
    ├── train/good/
    ├── test/
    └── ground_truth/
```

`train/good` делится с фиксированным seed; по умолчанию 90% используется для fit и 10% для `val_good` (с округлением числа validation-элементов вверх). В итоговой конфигурации `leather` применяется split 80%/20%: 196 fit- и 49 validation-изображений. Дефектные изображения не участвуют в fit или калибровке порогов. Split сохраняется и проверяется при повторных запусках.

## Команды

Основные команды используют те же итоговые конфигурации, что и notebook-демо. `inspect_data.py` проверяет данные и split, `fit.py` строит и сохраняет статистику PaDiM, `evaluate.py` оценивает test, а `infer.py` обрабатывает одно изображение.

```powershell
.venv\Scripts\python.exe scripts\inspect_data.py --config configs\experiments\padim_r18_bottle_l12.yaml
.venv\Scripts\python.exe scripts\inspect_data.py --config configs\experiments\validation_fraction\padim_r18_leather_l12_seed42_val20.yaml

.venv\Scripts\python.exe scripts\fit.py --config configs\experiments\padim_r18_bottle_l12.yaml
.venv\Scripts\python.exe scripts\fit.py --config configs\experiments\validation_fraction\padim_r18_leather_l12_seed42_val20.yaml

.venv\Scripts\python.exe scripts\evaluate.py --config configs\experiments\padim_r18_bottle_l12.yaml
.venv\Scripts\python.exe scripts\evaluate.py --config configs\experiments\validation_fraction\padim_r18_leather_l12_seed42_val20.yaml

.venv\Scripts\python.exe scripts\infer.py --config configs\experiments\padim_r18_bottle_l12.yaml --image data\bottle\test\broken_large\000.png
.venv\Scripts\python.exe scripts\infer.py --config configs\experiments\validation_fraction\padim_r18_leather_l12_seed42_val20.yaml --image data\leather\test\color\000.png
.venv\Scripts\python.exe -m pytest -q
```

Повторный fit перезаписывает артефакты соответствующей рабочей конфигурации; для запуска демо с уже сохранёнными моделями он не нужен. Первоначальные `configs/padim_r18_bottle.yaml` и `configs/padim_r18_leather.yaml` используют `layer1 + layer2 + layer3` и 10% validation. Они сохранены как baseline для экспериментов и не являются конфигурациями notebook-демо.

## Notebook-демо

Интерфейс демонстрации проекта — `notebooks/padim_demo.ipynb`. Он загружает итоговую сохранённую модель выбранной категории без повторного fit и показывает четыре панели: original, heatmap overlay с цветовой шкалой anomaly score, predicted mask и исходное изображение с контуром предсказанной маски. В заголовке указываются категория, предсказание, правильный класс и вердикт для нормального и дефектного примеров MVTec. Для своего изображения вне MVTec `test` правильный класс отображается как неизвестный.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.venv\Scripts\python.exe -m notebook notebooks\padim_demo.ipynb
```

Для смены категории измените `CATEGORY` на `bottle` или `leather` и повторно выполните ячейки загрузки модели.

## Артефакты и результаты

Каждый fit создаёт `stats.pt`, `config.yaml`, `feature_indices.pt`, `split.json` и `metadata.json`. Roundtrip-проверка сравнивает scores и heatmaps до/после сохранения.

- Данные: `outputs/data_inspection/<category>/`.
- Оценка: `outputs/evaluation/<experiment>/` (`metrics.json`, `predictions.json`, TP/TN/FP/FN-галереи).
- Одиночный инференс: `outputs/inference/<experiment>/`.

Пороги: 95-й percentile нормальных image scores и 99.9-й percentile нормальных pixel scores на `val_good`. Threshold по максимальному F1 на test не подбирается. Heatmap нормализуется сохранённым `display_max = 2 * pixel_threshold`.

## Логгирование экспериментов и W&B

Для W&B установите необязательную зависимость:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[wandb]"
```

В YAML задаются `experiment_name` и краткое `description`. Каждый `scripts/evaluate.py` создаёт один W&B run с конфигурацией, fit-метаданными, Image/Pixel-метриками, confusion matrix, precision/recall/F1/support для классов `Normal` и `Anomaly`, таблицей предсказаний и FP/FN-галереями. Локальные пути к run и артефактам сохраняются в `wandb_run.json` и в общей таблице `outputs/evaluation/experiments.csv`.

По умолчанию используется:

```yaml
wandb:
  project: mvtec-padim
  mode: offline
```

В `offline`-режиме все данные находятся только в локальном каталоге `wandb/`, синхронизация с сервером не выполняется. Последний run можно посмотреть в терминале командой `.venv\Scripts\wandb.exe leet`. Hosted-интерфейс W&B потребует отдельного явного `wandb sync`; без него сравнивать результаты можно по `experiments.csv`, локальным файлам и терминальному просмотрщику. Для работы без пакета W&B укажите `wandb.mode: disabled`.

## Набор экспериментов ResNet-18

`configs/experiment_plan.yaml` содержит 16 конфигураций: baseline и 7 вариантов для каждой из категорий `bottle` и `leather`. В каждом варианте относительно baseline меняется только один параметр, а `seed=42` сохраняется.

| Суффикс | Изменение относительно baseline |
|---|---|
| без суффикса | `layer1+layer2+layer3`, 100 случайных каналов, `cov_epsilon=0.01`, `gaussian_sigma=4`, 224×224 |
| `d200` | `feature_dim`: 100 → 200 |
| `l12` | Только ранние признаки `layer1+layer2` |
| `l23` | Только более глубокие признаки `layer2+layer3` |
| `eps0001` | `cov_epsilon`: 0.01 → 0.001 |
| `eps01` | `cov_epsilon`: 0.01 → 0.1 |
| `sigma2` | `gaussian_sigma`: 4 → 2 |
| `img256` | Входное разрешение: 224×224 → 256×256 |

Сначала можно проверить план без обучения, затем последовательно запустить одну категорию или отдельный эксперимент:

```powershell
.venv\Scripts\python.exe scripts\run_experiments.py --dry-run
.venv\Scripts\python.exe scripts\run_experiments.py --category leather --skip-existing
.venv\Scripts\python.exe scripts\run_experiments.py --experiment padim_r18_leather_d200 --skip-existing
```

Запуски выполняются последовательно, чтобы не искажать latency конкуренцией за CPU. При отсутствии `stats.pt` автоматически выполняется fit, затем evaluate. `--skip-existing` пропускает эксперименты с готовым `outputs/evaluation/<experiment_name>/metrics.json`. Без этого флага повторный evaluate создаёт новый локальный W&B run. `--force-fit` принудительно повторяет fit и перезаписывает артефакт, поэтому его следует использовать осознанно.

### Проверка устойчивости baseline и l12

`configs/stability_experiment_plan.yaml` содержит 8 дополнительных запусков: baseline и `l12` для `bottle` и `leather` с seed 0 и 1. Исходные результаты seed 42 не перезаписываются; у новых запусков отдельные `experiment_name`, каталоги артефактов и W&B runs.

```powershell
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\stability_experiment_plan.yaml --dry-run
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\stability_experiment_plan.yaml --skip-existing
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\stability_experiment_plan.yaml --experiment padim_r18_leather_l12_seed0 --skip-existing
```

После выполнения новые строки появятся в общей таблице `outputs/evaluation/experiments.csv`. Их следует сравнить с исходными запусками seed 42 по среднему и разбросу Image/Pixel AUROC, AUPRO, FP/FN и порогов. В этих конфигах `feature_seed` не задан и поэтому совпадает с `seed`: одновременно меняются train/val split и случайный выбор каналов.

### Изолированная проверка случайных каналов

Необязательный верхнеуровневый параметр `feature_seed` управляет только генерацией случайных индексов каналов. Если он не указан, используется значение `seed`, поэтому старые конфиги сохраняют прежнее поведение.

```yaml
seed: 42        # train/val split
feature_seed: 0 # только случайный выбор каналов
```

`configs/feature_seed_experiment_plan.yaml` содержит 4 запуска для `leather`: baseline и `l12` с фиксированным split seed 42 и feature seed 0 или 1. Вместе с уже выполненными конфигами seed 42 они образуют группы по три набора каналов при неизменном split.

```powershell
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\feature_seed_experiment_plan.yaml --dry-run
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\feature_seed_experiment_plan.yaml --skip-existing
```

В сводной таблице `experiments.csv` для новых результатов появится столбец `feature_seed`; при первом новом запуске заголовок старого CSV будет расширен без удаления предыдущих строк. Сравнивать следует FP/FN, пороги и метрики внутри каждой группы слоёв. Если результаты останутся близкими при разных `feature_seed`, нестабильность прежних повторов преимущественно связана со split, а не со случайными каналами.

### Парная проверка image threshold 0.99

`configs/calibration_experiment_plan.yaml` содержит 3 запуска `l12` для `leather` с `normal_score_quantile: 0.99`: split/feature seed 0, 1 и 42. Для каждого уже существует результат с quantile 0.95 при том же split и том же наборе каналов. Меняется только калибровка image threshold; `normal_pixel_quantile: 0.999` сохраняется.

```powershell
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\calibration_experiment_plan.yaml --dry-run
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\calibration_experiment_plan.yaml --skip-existing
```

После выполнения нужно сравнивать `seed0_q099` с `seed0`, `seed1_q099` с `seed1`, а `seed42_q099` с исходным `l12`. Основные критерии: уменьшение FP на всех трёх split, отсутствие роста FN и сохранение Pixel AUROC/AUPRO. Сравнение между разными seed без учёта этих пар не изолирует влияние quantile.

### Увеличение validation-набора до 20 %

`configs/validation_fraction_experiment_plan.yaml` содержит 3 запуска `l12` для `leather` с `val_fraction: 0.2` и прежним `normal_score_quantile: 0.95`. Для 245 нормальных train-изображений это даёт 49 элементов `val_good` вместо 25; fit уменьшается с 220 до 196. Split/feature seed 0, 1 и 42 сохраняются для парного сравнения с исходными запусками.

```powershell
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\validation_fraction_experiment_plan.yaml --dry-run
.venv\Scripts\python.exe scripts\run_experiments.py --plan configs\validation_fraction_experiment_plan.yaml --skip-existing
```

В отличие от эксперимента quantile 0.99, здесь меняются и fit-статистика, и calibration split, поэтому scores и Pixel-метрики могут немного отличаться. Основной критерий — меньший разброс image threshold и FP между seed без появления FN. Увеличение validation-набора снижает дисперсию оценки quantile, но не устраняет её полностью: для 95-го percentile даже с 49 значениями хвост составляет лишь около 2–3 наблюдений.

## Рабочие конфигурации после экспериментов

### Leather: `l12`, 20 % validation, image quantile 0.95

Рабочий YAML: `configs/experiments/validation_fraction/padim_r18_leather_l12_seed42_val20.yaml`. Используются ResNet-18, `layer1+layer2`, 100 случайных каналов, 196 fit- и 49 validation-изображений, `normal_score_quantile=0.95` и `normal_pixel_quantile=0.999`.

| Seed | Image AUROC | Pixel AUROC | AUPRO | Image threshold | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.000000 | 0.995298 | 0.990326 | 9.5352 | 12 | 0 |
| 1 | 0.995584 | 0.995540 | 0.989270 | 12.0124 | 1 | 0 |
| 42 | 0.997622 | 0.995019 | 0.989392 | 12.4062 | 1 | 0 |
| **Среднее ± std** | 0.997736 ± 0.002210 | 0.995286 ± 0.000260 | 0.989663 ± 0.000577 | 11.3179 ± 1.5564 | 4.67 ± 6.35 | 0 |

Этот вариант выбран как компромисс: меньше среднее число FP, чем при 10 % validation, нулевые FN и почти неизменная локализация. Разброс FP остаётся существенным, поэтому результат одного удачного seed не представляет всю устойчивость модели. Seed 42 используется для воспроизводимого инференса как исходный фиксированный seed, а не как доказательство его превосходства над другими.

```powershell
.venv\Scripts\python.exe scripts\infer.py --config configs\experiments\validation_fraction\padim_r18_leather_l12_seed42_val20.yaml --image data\leather\test\color\000.png
```

### Bottle: стабильный `l12`, но baseline даёт меньше FP

Для локализации рабочий YAML: `configs/experiments/padim_r18_bottle_l12.yaml` с 10 % validation и image quantile 0.95. Увеличение validation до 20 % на `bottle` не проверялось и автоматически из результатов `leather` не переносится.

| Вариант | Image AUROC | Pixel AUROC | AUPRO | FP | FN |
|---|---:|---:|---:|---:|---:|
| `l12`, среднее ± std по 3 seed | 0.996296 ± 0.001212 | 0.986110 ± 0.000241 | 0.959862 ± 0.000599 | 3.00 ± 0.00 | 0 |
| baseline, среднее ± std по 3 seed | 0.997090 ± 0.000916 | 0.983427 ± 0.001025 | 0.948227 ± 0.002252 | 1.67 ± 1.15 | 0 |

На `bottle` калибровка стабильнее, чем на `leather`, но `l12` даёт одни и те же 3 FP на каждом seed: `good/002`, `good/006`, `good/015`. Поэтому `l12` предпочтителен для локализации, а baseline остаётся разумным выбором, если важнее минимизировать FP при image classification.

## Первоначальные baseline-результаты CPU (seed 42)

| Категория | Image AUROC | Image AUPRC | Pixel AUROC | AUPRO@0.3 | Latency, мс/изображение |
|---|---:|---:|---:|---:|---:|
| bottle | 0.997619 | 0.999244 | 0.982894 | 0.946951 | 135.75 |
| leather | 0.999660 | 0.999883 | 0.991544 | 0.976478 | 147.93 |

Размер `stats.pt`: 120.83 MiB на категорию. Latency измерен batch inference на текущем CPU и зависит от оборудования и параллельных процессов.

AUPRO реализован на PyTorch с 8-connected регионами, 200 порогами и интегрированием до FPR=0.3. Перед непосредственным сравнением с публикациями его следует дополнительно сверить с официальным MVTec evaluation-кодом.

Тестовый набор использовался для оценки текущих заранее зафиксированных конфигураций. Это следует учитывать при сравнении нескольких экспериментов.

## Загрузка готовых моделей

Полные комплекты для Hugging Face подготовлены в `huggingface/mvtec-padim-bottle-r18-l12/` и `huggingface/mvtec-padim-leather-r18-l12-val20/`. Они включают веса, конфигурации, split, метрики, model cards, лицензии и точные inference-зависимости.

После загрузки моделей на Hugging Face их можно разместить в ожидаемых проектом каталогах:

```powershell
.venv\Scripts\python.exe -m pip install "huggingface_hub>=0.34,<2"
hf download saonefour/mvtec-padim-bottle-r18-l12 --repo-type model --local-dir artifacts/bottle/padim_r18_l12
hf download saonefour/mvtec-padim-leather-r18-l12-val20 --repo-type model --local-dir artifacts/leather/padim_r18_l12_seed42_val20
```

После этого notebook и CLI могут использовать готовые модели без повторного fit. Первый инференс дополнительно загрузит стандартные веса ResNet-18 через torchvision.

## Проверки перед публикацией

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\pre-commit.exe install
.venv\Scripts\pre-commit.exe run --all-files
.venv\Scripts\python.exe -m pytest -q
```

GitHub Actions выполняет Ruff и pytest на Python 3.10 и 3.12, а также запускает все pre-commit hooks на чистой копии репозитория.

## Публикация проекта

| Место | Что публиковать |
|---|---|
| GitHub | Исходный код `src/`, скрипты, YAML-конфиги, тесты, notebook, публичные результаты `docs/results/`, CI, `pyproject.toml`, README, отчёт и MIT LICENSE |
| Hugging Face | Два самодостаточных каталога из `huggingface/`: `bottle/l12` и `leather/l12_val20` |
| Только локально | `.venv`, MVTec data, `outputs`, W&B runs, кэши и тяжёлые артефакты промежуточных экспериментов |

Все YAML-конфиги экспериментов можно хранить на GitHub: они небольшие и нужны для воспроизводимости. Каталоги `data/`, `artifacts/`, `outputs/`, `wandb/` и файлы `*.pt` исключены через `.gitignore`. Публичная таблица `docs/results/experiments.csv` не содержит локальных путей.

Каждый HF-комплект содержит `stats.pt`, `feature_indices.pt`, `config.yaml`, `metadata.json`, `split.json`, `metrics.json`, `README.md`, `LICENSE`, `NOTICE` и `requirements-inference.txt`. `stats.pt` хранит статистику PaDiM и пороги, `feature_indices.pt` — выбранные каналы, model card — метрики, рабочий пример загрузки и ограничения. Стандартные ImageNet-веса ResNet-18 загружаются через torchvision и не дублируются. Промежуточные эксперименты на Hugging Face не нужны.

## Лицензии

Исходный код распространяется по MIT License, указанной в `LICENSE`. Модельные артефакты имеют отдельную лицензию CC BY-NC-SA 4.0 и attribution notices в соответствующих HF-каталогах. MVTec AD предоставляется MVTec Software GmbH на условиях CC BY-NC-SA 4.0; коммерческое использование датасета запрещено. Сам датасет в репозитории не распространяется: используйте [официальную страницу MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).

## Ограничения и следующие этапы

- Resize до `224 × 224` может менять пропорции объекта.
- Модель отдельно обучается для каждой категории; произвольные объекты не поддерживаются.
- Интерфейс проекта — только notebook `.ipynb`.
- PatchCore и эксперимент WideResNet-50 пока не реализованы.
