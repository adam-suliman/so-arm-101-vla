# Карта кода и экспериментов

Основной путь через проект начинается в [реальном контроллере](../scripts/real_slots.py) или в [симуляторе](../scripts/simv4_demo.py). Обе версии используют [модель slots-4](../scripts/simv4_slots_model.py) и [код времени](../src/simv4_slot_clock.py). Поиск, работа с приводами и проверка результата зависят от среды.

## Какой метод запустить

В таблице указаны аргументы для [rabbit-sim.cmd](../rabbit-sim.cmd). Например, `.\rabbit-sim.cmd --slots-tuned --check` проверяет ресурсы основного режима без запуска физики. Каждый вариант обращается к собственным весам и протоколам.

| Аргумент | Задача | Где читать код |
| --- | --- | --- |
| `--slots-tuned` | Девять поз обзора, YOLO, обновление 50 команд через каждые 10 тактов. До двух попыток и возврат | [Контроллер](../scripts/simv4_horizon_run.py), [выбор адаптера](../scripts/simv4_slots_extended.py) |
| `--slots` | Та же схема для исходного варианта slots-1 | [Запуск](../scripts/simv4_slots_run.py), [тест разных стартов](../scripts/simv4_slots_space.py) |
| `--slots-points` | Выученные ориентиры по девяти кадрам | [Инференс](../scripts/simv4_points_demo.py), [сеть ориентиров](../scripts/simv4_marks_net.py) |
| Без аргументов | key4, восемь опорных положений с последующим построением траектории | [Модель](../scripts/simv4_smol.py), [признаки](../src/simv4_intent.py), [оценка](../scripts/simv4_report.py) |
| `--online` и `--adaptive` | Ранняя остановка обзора, контроль хвата и адаптация камеры | [Онлайн-режим](../scripts/simv4_online_run.py), [калибровка](../scripts/simv4_adaptive.py) |
| `--eye` | Передача снимков обзора модели без YOLO | [Модель](../scripts/simv4_eye.py), [протокол](../experiments/rabbit-sim-v4/eye-protocol.json) |
| `--latent` | Девять кадров и один прогноз траектории без внешнего локализатора | [Модель](../scripts/simv4_latent_model.py), [аудит](../scripts/simv4_latent_report.py) |
| `--direct` | Прямые действия SmolVLA при видимой в начале фигурке | [Обучение](../scripts/simv4_direct_train.py), [DAgger](../scripts/simv4_direct_dagger.py), [запуск](../scripts/simv4_direct_demo.py) |
| `--sought` и `--sought-retry` | Поиск в секторе перед прямым управлением, вариант с повтором | [Поиск](../scripts/simv4_sought_scan.py), [повтор](../scripts/simv4_sought_retry_core.py) |
| `--clearance` | Сдвинутый коврик, проверка досягаемости и расстояний | [Сцена](../scripts/simv4_clearance_wide.py), [геометрия](../scripts/simv4_clearance_geometry.py) |

Проверка `--check` прошла для перечисленных режимов, а также для `--slots --sides` и `--slots --tumble` на исходной машине с локальными зависимостями. Новый полный эпизод после подготовки репозитория выполнен для `--slots-tuned`.

## Исследовательские ветви

| Вопрос | Реализация |
| --- | --- |
| Что даёт чистый вход RGB, поза и текст? | [50 действий за запрос](../scripts/simv4_chunk_model.py), [штатный путь LeRobot](../scripts/simv4_flow.py), [подготовка наблюдений](../scripts/simv4_pure_cache.py) |
| Что дают память, время и совмещение прогнозов? | [Horizon](../scripts/simv4_horizon_model.py), [временное усреднение](../src/simv4_temporal.py), [сравнение](../scripts/simv4_temporal_report.py) |
| Может ли поиск закончиться на третьей или шестой позе? | [Обзор из 3, 6 или 9 поз](../scripts/simv4_slots_live.py), [протокол](../experiments/rabbit-sim-v4-slots-live/protocol.json) |
| Что произойдёт при потере контакта? | [Контроль захвата](../src/simv4_feedback.py), [внесение срыва](../scripts/simv4_slots_slip.py), [физическая проверка](../scripts/simv4_slots_slip_physical.py), [перезахват](../scripts/simv4_unified_core.py) |
| Насколько важны свежий кадр, динамика и геометрия? | [Замена RGB](../scripts/simv4_feedback_slots.py), [изменение контактов и приводов](../scripts/simv4_slots_dynamics.py), [проверка влияния входов](../scripts/simv4_ablate.py) |
| Как выступают π0 и π0.5? | [Обучение на секторе](../scripts/simv4_pi_fit.py), [сравнение на 24 сценах](../experiments/rabbit-sim-v4-pi/sector24-with-so101.csv), [π на широкой выборке](../scripts/simv4_piwide_fit.py), [общая таблица](../experiments/rabbit-sim-v4-piwide/comparison.csv) |

Для автономных запусков `--horizon`, `--temporal` и `--slots-live` в исходной установке отсутствуют сохранённые файлы окончательного выбора. Их требуют [загрузчик](../scripts/simv4_horizon_demo.py) и [проверка живого обзора](../scripts/simv4_slots_live_spec.py). Сценарии обучения и сравнения сохранены как исследовательский код. Подставлять протокол другой модели нельзя, это изменит условия эксперимента.

## Данные, симулятор и стенд

- **Записи и обучение.** [Сбор LeRobot](../scripts/lerobot_record_windows.py), [подготовка real-v3](../scripts/prepare_rabbit_v3.py), [обучение на локальной GPU](../scripts/train_rabbit_v3.py), [запуск на H200](../scripts/h200_train_entry.py), [оценка на записях](../scripts/evaluate_rabbit_v3.py). Для исходных архивов предусмотрены `SO101_NOV_URL` и `SO101_DEC_URL`. Для переноса архивов H200 используются `SO101_ARCHIVE` и `SO101_ARCHIVE_SCP`.
- **YOLO.** [Выбор кадров](../scripts/prepare_rabbit_frames.py), [сборка датасета](../scripts/rabbit_yolo_data.py), [обучение](../scripts/train_rabbit_yolo.py), [F1](../scripts/plot_rabbit_f1.py), [прогон видео](../scripts/replay_rabbit_yolo.py). Итоговый профиль для стенда — [RGB с NMS](../experiments/rabbit-yolo-v1/nms/selection.json). В каталоге выше лежит раннее сравнение с CLAHE.
- **Геометрия.** [Сборка LeIsaac](../scripts/build_leisaac_scene.py), [кинематика](../scripts/so101_kinematics.py), [крепление камеры](../scripts/fit_wrist_camera.py), [приводы](../scripts/fit_so101_drives.py), [коврик](../scripts/fit_real_mat.py).
- **Физика и изображение.** [Контакты PhysX](../scripts/simv4_physx.py), [рендерер запястья](../src/simv4_render.py), [парная проверка RTX](../scripts/simv4_isaac_paired.py), [исполнение с RTX и окнами по 50 действий](../scripts/simv4_isaac_horizon_wide.py), [видео](../scripts/simv4_horizon_video.py).
- **Реальная рука.** [Телеоперация](../teleop.cmd), [IK с обзором](../scripts/real_ik_area.py), [подтягивание фигурки](../scripts/real_ik_slide.py), [возврат](../scripts/real_ik_return.py), [считывание STS](../scripts/real_sts_limits.py), [реальный контроллер slots-4](../scripts/real_slots_transfer.py), [RTC](../scripts/real_slots_rtc_policy.py), [выгрузка записей](../scripts/export_slots_live.py).

[Запуск](run.md) · [Обучение](training.md) · [Результаты](results.md) · [На главную](../README.md)
