# appeals-competence
ВКРБ по пакетной классификации обращений граждан по компетенции Банка России.

## От исследования к системе

НИР сравнивает методы классификации и обосновывает выбор метода и двух рабочих порогов. ВКРБ применяет эти результаты в сценарии оператора: загрузка пакета, автоматическое решение по уверенным случаям, ручная проверка спорных и выгрузка итогов по всему пакету.

Ключевые выводы НИР переводятся в требования с проверяемым результатом. Например, рабочая точка задаёт три исхода классификации, а сквозное испытание на синтетическом пакете проверяет границы порогов, ручную проверку и соответствие выгрузки входным данным. Производительность автоматической обработки измеряется на пакетах разных размеров с фиксацией условий испытаний. [Спецификация продукта](https://github.com/mikhailvokhrameev/appeals-competence/issues/17)

## Запуск

```bash
uv sync                      # окружение (эмбеддер: uv sync --extra embed)
cp .env.example .env         # заполнить значения, .env не коммитится
uv run pytest                # тесты
```

Синтетический dev базового метода и последующая оценка выполняются в
изолированном каталоге:

Параметр `--data synthetic` принудительно включает поддельные LLM и эмбеддер:
настроенные сетевые адреса и модели при этом не используются. Состояние и
замки находятся в `<out>/_state`. Каталог результата не должен пересекаться
с настроенными `APPEALS_DATA_DIR` и `APPEALS_CACHE_DIR` или содержать
символические ссылки.

```bash
uv run python -m appeals.cli run experiments/configs/smoke.yaml --stage dev --data synthetic --fake --out /tmp/appeals-smoke
uv run python -m appeals.cli run experiments/configs/smoke.yaml --stage holdout --data synthetic --fake --out /tmp/appeals-smoke
```

На синтетике обе стадии выбранного метода можно выполнить одной командой:

```bash
uv run python -m appeals.cli run experiments/configs/exp1_grouped_smoke.yaml --stage cycle --data synthetic --out /tmp/appeals-exp1 --methods hybrid
```

Для следующего метода оставьте тот же конфиг и каталог. Метрики и манифест
каждой стадии сохраняются в `<out>/<эксперимент>/<метод>/<стадия>/`.
Повторный запуск проверяет совместимость уже сохранённых стадий.
Каскад использует оценки `llm_zero` и `llm_verify`, гибрид использует
`encoder_lr` и `llm_few`. Команда сама готовит недостающие зависимости.
Три голоса на запись имитируются заглушкой, а маршруты подбираются на общих
OOF-оценках dev и затем фиксируются. Полный цикл дополняет совместимый
каталог до восьми методов и строит сравнение:

```bash
uv run python -m appeals.cli run experiments/configs/exp1_grouped_smoke.yaml --stage cycle --data synthetic --out /tmp/appeals-exp1
```

В `/tmp/appeals-exp1/exp1_grouped_smoke/` появятся `comparison.json`,
Markdown-таблица в `tables/` и PNG в `figures/`. При сбое повторите ту же
команду: завершённые совместимые стадии будут переиспользованы. Если
программа сообщает о смене протокола или несовместимости, используйте
новый синтетический каталог. Этот профиль проверяет групповую схему
на фиксированных технических настройках. Для воспроизведения опубликованных
результатов используется сохранённый агрегат группового исследования.

Защищённый групповой профиль использует приватный базовый конфиг
`exp1_base` с общим разбиением `exp1` и явно допущенный API-профиль
на основе `experiments/configs/exp1_grouped_api.yaml`. Для каждой стадии
указываются её утверждённые лимиты. Команды для допущенного будущего
прогона:

```bash
uv run python -m appeals.cli run <base-config> --stage dev --api-profile <dev-profile> --methods hybrid
uv run python -m appeals.cli run <base-config> --stage dev --api-profile <dev-profile>
uv run python -m appeals.cli run <base-config> --stage policies --api-profile <dev-profile>
uv run python -m appeals.cli run <base-config> --stage holdout --api-profile <holdout-profile> --base-python <python> --base-source <src>
```

Первый вызов выполняет dev зависимостей гибрида, второй дополняет комплект.
Стадия `policies` подбирает пороги и фиксирует бинарные и трёхисходные
политики. Holdout требует полный замороженный комплект и резервирует общее
разбиение перед оценкой. Голоса, оценки и ресурсы сохраняются в
`APPEALS_DATA_DIR`. Для dev можно указать существующие приватные
`--votes-dir` и `--policies-dir`; по умолчанию используются
`grouped-dev/votes` и `grouped-dev/policies` внутри каталога данных.
Повторный holdout с тем же контекстом допускается только для незавершённой
резервации, с проверкой остатка лимита. Неполные голоса блокируют сравнение.
Для завершённого исследования используйте сохранённые агрегаты. [Задача №49](https://github.com/mikhailvokhrameev/appeals-competence/issues/49).

Словарный `keywords` не входит в подтверждающее сравнение до установления
происхождения правил. Его технический dev на синтетике запускается отдельно:

```bash
uv run python -m appeals.cli run experiments/configs/keywords_smoke.yaml --stage dev --data synthetic --out /tmp/appeals-keywords
```

Это проверка контура, её показатели не являются результатами исследования.
OneJev также не входит в обязательное сравнение; условия и команда отдельного
синтетического пилота приведены в [описании пилота](docs/methods/onejev-pilot.md).
Прежние подходы с тематическими LLM-признаками и CatBoost, кластеризацией
эмбеддингов и синонимической аугментацией в этот контур не перенесены;
команд их запуска в этом репозитории нет.

Повторный dev использует сохранённый результат после проверки контекста и
целостности файлов. Старые состояния без контрольных сумм OOF автоматически
не переиспользуются: сохраните имеющиеся результаты. Для несовместимого
состояния новый dev требует явного `--new-dev` и сам по себе не даёт нового
допуска к holdout. Для сохранённых реальных результатов не запускайте новый
dev ради восстановления контрольных сумм.

Приватные конфиги, созданные скриптами `prepare_base_dev.py` и
`prepare_exp1_reduced_plan.py`, можно переносить вместе с соседним
`protocol.yaml`. Поле `protocol_path_base: config` задаёт путь протокола
относительно каталога конфига. Без этого поля относительные пути отсчитываются
от текущего каталога, поэтому команды запускаются из корня проекта; абсолютные
пути также поддерживаются.

## Воспроизводимость и структура

Команды выполняются из корня репозитория. `src/appeals/cli.py` — точка
входа; `src/appeals/models/` содержит реестр и реализации методов,
`src/appeals/eval/` — оценку и защиту стадий, `src/appeals/experiments/` —
протокол и оркестрацию. Конфигурации и протокол находятся в `experiments/configs/`,
синтетические размеченные данные и правило метки — в `data/synthetic-sample/`.
В `scripts/` находятся обслуживающие команды защищённого профиля и генераторы
отчётных материалов.

Для чистой копии достаточно `uv sync` и поставляемой синтетики. Проверка
входа и два независимых полных цикла:

```bash
uv run python -m appeals.cli check-data experiments/configs/exp1_grouped_smoke.yaml --data synthetic
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir=$(mktemp -d)
for run in a b; do
  uv run python -m appeals.cli run experiments/configs/exp1_grouped_smoke.yaml --stage cycle --data synthetic --out "$run_dir/$run"
done
for method in all_cb tfidf_lr encoder_lr llm_zero llm_few llm_verify cascade hybrid; do
  uv run python -m appeals.cli run experiments/configs/exp1_grouped_smoke.yaml --stage cycle --data synthetic --out "$run_dir/$method" --methods "$method"
done
```

Сопоставляйте разбиения в `_state/splits/`, оценки и зафиксированные решения
в `_state/runs/`, файлы `metrics.json` каждой стадии. Время и ресурсы — в
`manifest.json` и в итоговом сравнении. Число вызовов для маршрута при
самостоятельном применении отличается от затрат на подготовку общих оценок.
Проверенные условия и результаты технической проверки приведены в
[журнале воспроизводимости](docs/journal/exp1-reproducibility.md). [Задача №50](https://github.com/mikhailvokhrameev/appeals-competence/issues/50).

Для разрешённого защищённого прогона подготовьте размеченные файлы JSONL
или XLSX и `label_rule.yaml` согласно правилу метки и конфигу, разместите
их в `APPEALS_DATA_DIR`, настройте локальный артефакт эмбеддера и API через
`.env`. Выполните `uv run python -m appeals.cli check-data <base-config>` и
проверьте допуск и лимиты согласно навыку `run-experiment`. Для восстановления
старого замороженного комплекта сохраняйте исходную ревизию кода, окружение,
приватные конфиги и файлы состояния. Изменение кода меняет отпечаток среды.

Согласованные Банком России агрегаты эксперимента 1 входят в репозиторий
([задача №51](https://github.com/mikhailvokhrameev/appeals-competence/issues/51)).

- [Сводка состава выборки](experiments/results/exp1-dataset-summary.json)
  содержит численность, распределение по классам и тематике, характеристики
  длин и групп для подраздела 1.2.
- [Групповой агрегат](experiments/results/exp1-grouped-holdout.json) содержит
  метрики методов и подгрупп, парные сравнения, сценарии трёх исходов и
  показатели затрат. Из него строятся таблицы и рисунки экспериментов 1 и 3.

```bash
uv run python scripts/render_grouped_holdout_results.py
uv run python scripts/render_exp2_results.py
```

Выходы находятся в `build/generated/`. Для передачи другого согласованного
группового агрегата используйте `--input`. При отсутствующем файле генератор
завершится с ошибкой и укажет его путь.

По всем парам для дополнительного теста МакНемара сохранены числа
расхождений `b` и `c`. Из-за повторяющихся групп в публичной версии
`mcnemar.pvalue` принимает `null`, а `mcnemar.reason` —
`repeated_groups`. Остальные результаты сравнений сохранены из исходного
агрегата. Повторная оценка holdout для генерации не требуется.
