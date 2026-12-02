# Схема работы `src/ai_review`

Документ с диаграммами Mermaid. Откройте в IDE/GitHub/браузере — диаграммы масштабируются.
Для экспорта в SVG/PNG/PDF: `npx @mermaid-js/mermaid-cli -i SCHEMA.md -o schema.pdf`.

## 1. Основной поток `review-staged`

```mermaid
sequenceDiagram
    autonumber
    actor U as Пользователь
    participant CLI as cli.py
    participant GIT as git_client
    participant M as ReviewManager
    participant S as DiffSanitizer
    participant A as ai_client
    participant B as benchmarks

    U->>CLI: review-staged [--skip-ai]
    CLI->>GIT: git diff --cached
    GIT-->>CLI: diff
    CLI->>GIT: git status --porcelain
    GIT-->>CLI: file_list (рабочее дерево, не diff!)
    CLI->>A: health_check()
    A-->>CLI: True / False
    alt Ollama недоступен и нет --skip-ai
        CLI-->>U: exit 1
    end
    CLI->>M: review_diff(diff, file_list)
    M->>B: start_benchmark_session()
    M->>S: sanitize(diff, file_list)
    S->>S: фильтр файлов → лимиты → маска секретов
    alt high-risk NDA
        S-->>M: NDASensitiveDataDetected
        M->>B: finish(success=False, nda_status=blocked)
        M-->>CLI: success=False, nda_detected=True
    else обычный путь
        S-->>M: sanitized_diff
        M->>A: generate(system_prompt, user_prompt + diff)
        A-->>M: текст ответа модели
        M->>M: _parse_review_result() → JSON
        M->>B: finish(success=True)
        M-->>CLI: dict (summary, issues, ...)
    end
    CLI->>U: logger.info(результат)
```

## 2. Структура модуля

```mermaid
flowchart LR
    subgraph CLI["cli.py — команды"]
        C1["review-staged"]
        C2["review-last"]
        C3["review-branch"]
        C4["bench"]
        C5["changelog / pr-template"]
        C6["lint"]
    end

    subgraph CORE["Оркестрация"]
        M["ReviewManager"]
    end

    subgraph IN["Вход"]
        G["git_client<br/>subprocess git"]
        S["diff_processor<br/>DiffSanitizer"]
    end

    subgraph AI["Модель"]
        F["create_ai_client"]
        H["Ollama HTTP"]
        L["Ollama CLI"]
        O["OpenAI-compatible"]
    end

    subgraph OUT["Выход"]
        B["benchmarks<br/>JSONL-файлы"]
        ST["_store_result<br/>TODO MongoDB"]
        LOG["logger"]
    end

    C1 & C2 & C3 & C4 --> M
    C1 & C2 & C3 --> G
    C5 -.-> G
    C6 -.->|ruff/mypy| C6
    M --> S
    M --> F
    F --> H & L & O
    M --> B
    M -.-> ST
    M & CLI & S & B --> LOG
```

## 3. Выбор AI-клиента (`create_ai_client`)

```mermaid
flowchart TD
    P{"AI_REVIEW__PROVIDER?"}
    P -->|"ollama"| HH["OllamaHttpClient<br/>/api/chat"]
    P -->|"ollama-cli"| LL["OllamaLocalClient<br/>subprocess: ollama run"]
    P -->|"openai-compatible"| OAI["OpenAICompatibleClient<br/>/chat/completions"]
```

## Карта файлов

| Файл | Роль | Важное |
|---|---|---|
| `cli.py` | разбор аргументов, вывод, health-check | каждый review-* сам создаёт event loop; `--skip-ai` = только санитизация |
| `manager.py` | «мозг»: санитизация → модель → парсинг → бенчмарк | владелец benchmark-сессии; `storage_enabled` в CLI всегда `False` |
| `diff_processor.py` | NDA: исключение файлов, маска секретов, лимиты | high-risk проверка идёт **после** маскирования |
| `git_client.py` | обёртки над `git diff/status/show` | `file_list` берётся из `status`, а не из diff |
| `ai_client.py` | HTTP/CLI клиенты Ollama и OpenAI-совместимых | явный `AI_REVIEW__PROVIDER`; httpx-клиент инжектируется, создаётся лениво |
| `benchmarks.py` | JSONL-метрики | глобальный `tracker` на весь процесс |
| `domain_models.py` | доменные модели ревью (pydantic): `DiffFile`, `DiffHunk`, `ReviewResult`, `ReviewVerdict`, `ReviewSession`, `BenchmarkRecord`, типы `FileStatus`/`Severity`/`NDAStatus` | `ReviewResult`/`ReviewSession` пока не используются (задел под MongoDB-storage), результат — `dict`; `ReviewVerdict` парсится из ответа модели |
| `provider_schemas.py` | схемы ответов провайдеров: `AIMetrics`, `AIResponse` (dataclass), `OllamaTimings`, `OpenAI*` | парсинг сырого HTTP-ответа Ollama/OpenAI-совместимых до доменной обработки |
| `config.py` | env-настройки `AI_REVIEW__*` | `.env` не читается, только окружение процесса |
| `exceptions.py`, `logger.py` | ошибки и логгер | уровень из `AI_REVIEW__LOG_LEVEL` |

## Разделение доменных моделей и схем провайдеров

Модуль намеренно разделяет два вида pydantic-моделей — они не дублируют друг друга, а работают на разных слоях:

| Слой | Файл | Что описывает | Кто использует |
|---|---|---|---|
| Доменный | `domain_models.py` | Бизнес-сущности ревью: вердикт (`ReviewVerdict`), результат (`ReviewResult`), сессия (`ReviewSession`), бенчмарк-запись (`BenchmarkRecord`), структура diff (`DiffFile`/`DiffHunk`), статусы (`NDAStatus` и т.п.) | `manager.py` (парсинг вердикта), `benchmarks.py` (запись метрик в JSONL) |
| Провайдерный | `provider_schemas.py` | Структура ответа конкретного провайдера: тайминги Ollama (`OllamaTimings`), OpenAI-совместимый ответ (`OpenAIResponse`), нормализованные метрики (`AIMetrics`), обёртка ответа (`AIResponse`) | `ai_client.py` (парсинг сырого HTTP-ответа), `manager.py` (`AIMetrics`/`AIResponse`) |

Поток данных: сырой ответ провайдера → `provider_schemas` (`AIMetrics`/`AIResponse`) → парсинг в `manager` → доменная модель `domain_models` (`ReviewVerdict`) → запись в `benchmarks` (`BenchmarkRecord`).

`BenchmarkRecord` и `AIMetrics` содержат похожие поля метрик (`tokens_per_second`, `prompt_tokens`, `model_load_seconds` и т.д.), но `AIMetrics` — это нормализованные метрики **из HTTP-ответа провайдера**, а `BenchmarkRecord` — итоговая запись **сессии для JSONL-бенчмарка**.

## Что важно понять

1. **Данные никуда не «ходят» сами** — всё линейно: diff → маска → промпт → ответ → JSON → лог.
2. **`file_list` ≠ файлы diff.** Он из `git status`, поэтому фильтр `.env`/`.pem` для `review-last`/`review-branch` может не сработать.
3. **`skip_ai` обходит менеджер целиком** — только `DiffSanitizer`, без модели и бенчмарка.
4. **Модель видит только diff**, без файлов проекта: контекста нет, RAG удалён.
5. **`changelog` и `pr-template` — заглушки**, модель не вызывают.
