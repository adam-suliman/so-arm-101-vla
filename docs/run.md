# Запуск и проверка

Все команды выполняются из корня проекта. Для просмотра результатов достаточно Python 3.12. Новый физический эпизод требует подготовленных ресурсов. Команды для симулятора и стенда используют разные процессы.

## 1. Чистая копия репозитория

```powershell
git clone https://github.com/adam-suliman/so-arm-101-vla.git
cd so-arm-101-vla
py -3.12 -m venv .venv-review
$review = '.\.venv-review\Scripts\python.exe'
& $review -m pip install -r requirements-review.txt
& $review tools/check_results.py --replay
& $review tools/run_tests.py
```

[Автономный набор](../tools/run_tests.py) проверяет детекцию, поиск, построение команд, повторный захват в симуляторе, время действий, оценку укладки и контрольные суммы. На Linux и macOS используйте `.venv-review/bin/python`. Для базовой сверки без установки пакетов выполните `python tools/check_results.py`.

Для статической проверки применялись Ruff 0.17.8 и Python 3.12. Правила находятся в [pyproject.toml](../pyproject.toml). Снимки исторических экспериментов исключены из форматирования, поскольку их исходные байты входят в протоколы.

```bash
ruff check .
ruff format --check .
python -m compileall -q src scripts tools tests experiments
```

## 2. Симуляция с новым инференсом

Рабочая конфигурация проверена на Windows x64, Python 3.12.12, NVIDIA GeForce RTX 5070 Ti Laptop, Isaac Sim 5.1 и LeIsaac. Для камеры используется рендерер проекта, физику контактов считает PhysX. Внешний вид в ролике и вход модели можно сопоставить по одному такту.

```powershell
python tools/check_assets.py
```

Команда только читает файлы. В чистом клоне она перечислит отсутствующие ресурсы и завершится с кодом 1. Для проверки другой установки укажите `--root` с путём к её корню. [Список зависимостей эпизода](../experiments/rabbit-sim-v4/release/demo.json) и [дополнительные файлы](../experiments/rabbit-sim-v4/release/runtime.json) содержат SHA-256. Файлы собственного чекпоинта и подготовленного кэша входят в локальную поставку проекта. Публичный релиз содержит исходники и видео.

| Путь в установке | Что нужно |
| --- | --- |
| `.cache/policy-env` | Python с PyTorch 2.11.0+cu128, LeRobot 0.6.2, Transformers 5.5.4, Safetensors и OpenCV. [Версии для Windows](../experiments/rabbit-search-v1/requirements-smolvla.txt) |
| `.cache/simv4-extra` | SciPy 1.15.3 и USD Core 25.11. `rabbit-sim.cmd` подключает этот каталог через `PYTHONPATH` |
| `.cache/isaac/sim` | Дистрибутив Isaac Sim с `python.bat`. [Запуск Kit](../scripts/isaac_local.ps1) |
| `.cache/backbone/<revision>` | Конфигурация и токенизатор [SmolVLM2](../experiments/rabbit-search-v1/backbone.json). Веса зрительно-языковой части входят в real-v3 |
| `sim/vendor` | [Ассеты LeIsaac](../scripts/fetch_leisaac_assets.py) и [подготовленная модель фигурки](../scripts/prepare_flora_rabbit.py). Для второй нужен исходный [архив команды](../configs/flora_rabbit_asset.json) |
| `.cache/simv4-render` | `scene.npz` из [USD-экспортёра](../scripts/simv4_render_export.py) и `raster_fast.dll` из [сборщика](../scripts/simv4_render_build.py) с Zig 0.13.0 и AVX2 |
| `experiments/rabbit-sim-v4*` | Калибровка `aim.npz`, оценщики поз RGB и multiface, TorchScript [YOLO26s](../experiments/rabbit-sim-v4-yolo/torchscript.json) |
| `outputs/rabbit-real-v3/extended/best-012500/pretrained_model` | `config.json` и `model.safetensors` исходной SmolVLA |
| `outputs/rabbit-sim-v4/{slots-1,slots-4}` | Для каждого нужны `info.json`, `result.json` и `best.safetensors`. Первая версия нужна при проверке исходного профиля |
| `outputs/rabbit-sim-v4-rgb6/first` | `weights.npz` и `weights.json` для уточнения позы |

На подготовленной машине

```powershell
.\rabbit-sim.cmd --slots-tuned --check
.\rabbit-sim.cmd --slots-tuned --count 1 --begin 861000 --scene 293.34 126.715 139.996 172.468 -123.979
```

Пять значений после `--scene` задают X и Y фигурки в миллиметрах, угол в градусах и X и Y центра цели в миллиметрах. Это округлённая расстановка из первого эпизода ролика. В новом [контрольном прогоне](../experiments/rabbit-sim-v4/release/demo.json) получены 45 прогнозов, одна попытка, полная укладка и возврат. Запас до края составил 7,095 мм. У исходного трека координаты заданы точнее.

Для трёх новых расстановок с сохранением роликов

```powershell
.\rabbit-sim.cmd --slots-tuned --count 3 --begin 4100 --video --fps 30 --speed 1
```

Путь серии печатается в консоли. В `outputs/rabbit-sim-v4/<серия>` остаются параметры, `episodes.jsonl`, треки и `checked.json`. Ролик будет в `outputs/rabbit-sim-v4-video/<серия>/replay.mp4`. При `--check` Kit не запускается. При реальном прогоне память проверяют до загрузки модели и перед запуском физики.

### Как проверяются версии исходников

Ранее собранные данные ссылаются на SHA-256 исходных скриптов до форматирования. [Таблица соответствий](../configs/benchmark_sources.json) связывает две конкретные редакции каждого затронутого Python-файла. [Сравнение](../src/benchmark_sources.py) требует совпадения пути и хеша. Изменение после выпуска обнаруживается. Для конфигураций, весов, USD, датасетов и библиотек требуется точное совпадение байтов. При записи новой серии сохраняются фактические хеши текущего кода.

Тесты с локальными зависимостями запускаются по модулям, чтобы изолировать память Kit, OpenCV и проверку Windows Job. Кроме установки симулятора им нужны сохранённые серии, калибровка, исходные файлы экспериментов и инструменты обработки видео.

```powershell
.\.cache\policy-env\Scripts\python.exe -B -X utf8 tools\run_tests.py --local
```

## 3. Реальная SO-101

На стенде использованы три окружения. `.cache/teleop/venv` содержит контроллер и драйверы, `.cache/yolo-env` запускает [детектор](../experiments/rabbit-search-v1/requirements-yolo.txt), `.cache/policy-env` обслуживает SmolVLA. Для детектора нужен [профиль RGB с NMS](../models/rabbit-yolo26s-nms-v1/inference.json) и `best.pt` в том же каталоге. Стендовый процесс использует Python 3.12, LeRobot 0.6.2, feetech-servo-sdk 1.0.0, pyserial 3.5, USD Core 25.11 и OpenCV 4.13.0. Старый `requirements-hardware.txt` относится к отдельному сценарию настройки оборудования.

1. Заполните `configs/hardware.local.json` по [примеру](../configs/hardware.example.json). ID и калибровка должны принадлежать конкретной руке. Калибровка follower хранится в `outputs/calibration/follower/<id>.json`.
2. Проверьте крепление камеры, масштаб и положение коврика, настройки [геометрии](../configs/real_mat.json) и [поправки захвата](../scripts/real_slots_transfer.py). Уберите помехи из рабочей зоны. До движения проверьте траекторию по сохранённому снимку.
3. Режим `check` читает JSON, вычисляет переход в обзор и станции сканирования без открытия USB. Если снимка ещё нет, [rabbit-limits.cmd](../rabbit-limits.cmd) считывает состояние подключённой руки без записи команд движения.

```powershell
.\rabbit-limits.cmd --samples 12
$snapshot = Read-Host 'Путь к readback.json'
.\rabbit-slots.cmd check "$snapshot"
```

Укажите путь к файлу `readback.json` из выведенного каталога. Для подготовленного стенда с оператором рядом и доступной аварийной остановкой выберите **один** режим.

| Команда | Что запустится |
| --- | --- |
| `.\rabbit-slots.cmd sync` | Поиск, перенос и возврат в режиме, использованном для реального видео |
| `.\rabbit-slots.cmd rtc` | Тот же адаптер с расчётом следующего блока во время движения. Режим по умолчанию |
| `.\rabbit-ik.cmd` | Отдельный геометрический контроллер с обратной кинематикой |
| `.\rabbit-vla.cmd` | Ранний вариант с real-v3 extended без адаптера slots-4 |

В окне `slots-4` движение разрешено при удержании пробела. Отпускание даёт паузу, Esc останавливает проход. После остановки приводы могут сохранять удержание. Не заходите рукой под нагруженный захват. Проверяйте факт укладки на записи отдельно от сообщения о возврате.

У каждой попытки собственный каталог `outputs/real-ik/slots-live-*`. [Экспорт видео](../scripts/export_slots_live.py) использует `live.avi` и `live.csv`. [Повтор на виртуальной шине](../tests/replay_slots_rtc.py) требует двух оригинальных записей с кадрами, измеренными состояниями и журналами запросов. Для него не нужны открытые моторные порты.

[Результаты](results.md) · [Архитектура](architecture.md) · [Карта методов](methods.md)
