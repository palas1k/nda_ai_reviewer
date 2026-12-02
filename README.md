# AI Code Review Module

## Overview

**`src/ai_review`** — это локальный модуль для ревью кода с использованием локальной ИИ-модели (Ollama). Все данные остаются на вашем компьютере, ничего не уходит в сеть по умолчанию.

Проект создан с целью:
- Проверять `git diff` на соблюдение стандардов кода (KISS, паттерны, аннотации типов)
- Защищать НДА (non-disclosure data) — не передавать секреты, токены, пароли в ИИ
- Давать автоматическое описание изменений для PR/MR
- Замерять производительность нейросети
- Хранить историю ревью в MongoDB

## Архитектура

Модуль следует паттерну **Router → Manager → Storage** (как и весь проект):

```
Router (CLI) → Manager (оркестрация) → Storage (MongoDB)
```

Ключевые компоненты:
- **`git_client.py`** — получение `git diff` через `subprocess`
- **`diff_processor.py`** — санитизация diff (защита НДА, маска секретов, лимиты)
- **`ai_client.py`** — клиент для Ollama (HTTP или локальный `ollama run`)
- **`manager.py`** — координация всего процесса
- **`benchmarks.py`** — замеры latency и успеха
- **`domain_models.py`** — доменные модели ревью (pydantic): вердикт `ReviewVerdict`, результат `ReviewResult`, сессия `ReviewSession`, бенчмарк-запись `BenchmarkRecord`, структура diff `DiffFile`/`DiffHunk`, типы `NDAStatus`/`Severity`/`FileStatus`
- **`provider_schemas.py`** — схемы ответов провайдеров: `AIMetrics`, `AIResponse`, `OllamaTimings`, `OpenAIResponse` и вложенные модели (используются при разборе сырого HTTP-ответа)

> **`domain_models.py` и `provider_schemas.py` не дублируют друг друга.** Это два разных слоя:
> `provider_schemas.py` описывает форму ответа конкретного провайдера (Ollama/OpenAI) до обработки,
> а `domain_models.py` — бизнес-сущности самого ревью (вердикт, сессия, бенчмарк), которые хранятся и логируются.
> Похожие по смыслу поля метрик (`tokens_per_second`, `prompt_tokens`, `model_load_seconds` и т.д.)
> в `AIMetrics` — это нормализованные значения из HTTP-ответа, а в `BenchmarkRecord` — итоговая запись сессии для JSONL.

## Установка

### 1. Установка зависимостей
```bash
# Основной проект
pip install -r requirements.txt

# dependencies specifically for ai_review
pip install -r requirements-ai.txt
```

### 2. Запуск Ollama
Установите и запустите Ollama на вашем компьютере:
```bash
ollama serve
```

Скачайте нужную модель:
```bash
ollama pull qwen2.5-coder:7b
```

### 5. Переменные окружения
Создайте файл `.env` в корне проекта (или используйте существующую систему переменных):

```env
# AI Review settings
AI_REVIEW__ENABLED=true
AI_REVIEW__PROVIDER=ollama          # ollama | ollama-cli | openai-compatible
AI_REVIEW__BASE_URL=http://127.0.0.1:11434  # если используете HTTP API
AI_REVIEW__MODEL_NDA=qwen2.5-coder:7b    # модель для кода под НДА
AI_REVIEW__MODEL_NON_NDA=              # модель для не-NDA кода (опционально)
AI_REVIEW__MAX_FILES=20
AI_REVIEW__MAX_LINES=500
AI_REVIEW__LOG_LEVEL=INFO

# Trusted AI endpoints / trust services to probe with `endpoints --check-all`
AI_REVIEW__TRUSTED_ENDPOINTS=http://127.0.0.1:11434,https://llm-gateway.internal/v1
AI_REVIEW__ENDPOINT_CHECK_TIMEOUT=5.0

# Optional: Langfuse (self-hosted)
AI_REVIEW__LANGFUSE_ENABLED=false
AI_REVIEW__LANGFUSE_PUBLIC_KEY=
AI_REVIEW__LANGFUSE_SECRET_KEY=
AI_REVIEW__LANGFUSE_HOST=http://localhost:3000

# Optional: Snapshots
AI_REVIEW__Snapshots_PATH=/ai_review_backups
```

### 6. Запуск

```bash
# Review staged changes (для pre-commit хука)
python -m src.ai_review.cli review-staged

# Review last commit
python -m src.ai_review.cli review-last

# Review between branches
python -m src.ai_review.cli review-branch --base develop --head feature/xyz

# Generate changelog
python -m src.ai_review.cli changelog --from v1.0.0 --to HEAD

# PR/MR template
python -m src.ai_review.cli pr-template --base develop --head feature/xyz

# Benchmarks
python -m src.ai_review.cli bench --repeat 3

# Linting
python -m src.ai_review.cli lint

# AI endpoints / trust services health check
python -m src.ai_review.cli endpoints --check-all
```

## Команды CLI

### `review-staged`
Анализирует staged изменения (файлы, подготовленные к коммиту).
- Проверяет NDA-содержимое
- Выводит issues и suggestions
- Возвращает код выхода 1 при высокоSeverity ошибках (можно использовать в pre-commit)

### `review-last`
Анализирует diff последнего коммита.

### `review-branch`
Анализирует diff между двумя ветками:
```bash
ai-review review-branch --base develop --head feature/xyz
```

### `changelog`
Генерирует changelog:
```bash
ai-review changelog --from v1.0.0 --to HEAD
```

### `pr-template`
Генерирует шаблон описания PR/MR.

### `bench`
Запуск бенчмарков производительности:
```bash
ai-review bench --repeat 5  # 5 повторений одного и того же diff
```

### `lint`
Запуск линтеров (ruff, mypy) для модуля `ai_review`.

### `endpoints`
Показывает, куда обращается ИИ, и проверяет доступность AI-эндпоинтов / сервисов доверия.

```bash
# Проверить только текущий настроенный эндпоинт (BASE_URL/PROVIDER)
ai-review endpoints

# Проверить текущий + все эндпоинты из AI_REVIEW__TRUSTED_ENDPOINTS
ai-review endpoints --check-all

# Машиночитаемый вывод (для CI/мониторинга)
ai-review endpoints --check-all --json
```

Для каждого эндпоинта выводится: имя, провайдер, URL, модель, статус (`OK`/`FAIL`)
и латентность проверки. Код выхода `1`, если хотя бы один эндпоинт недоступен —
удобно для health-проверок в CI.

Список доверенных эндпоинтов задаётся через `AI_REVIEW__TRUSTED_ENDPOINTS`
(через запятую), таймаут проверки — `AI_REVIEW__ENDPOINT_CHECK_TIMEOUT`.
Все доверенные эндпоинты проверяются тем же провайдером и моделью, что и текущий
(`AI_REVIEW__PROVIDER` / `AI_REVIEW__MODEL_NDA`).

## Защита НДА (NDA Protection)

Модуль имеет встроенные механизмы защиты неразгласительных данных:

1. **Исключение файлов** по паттернам:
   - `.env*, *.pem, *.key, secrets*.py, local.env, dev.env`

2. **Маскарование секретов** в содержимом diff:
   - API ключи (`sk-...`, `pk-...`)
   - GitHub токены (`ghp_...`)
   - Пароли (`password=...`)
   - Приватные ключи (`-----BEGIN PRIVATE KEY-----`)

3. **Лимиты**:
   - Максимум `MAX_FILES` файлов на один раз
   - Максимум `MAX_LINES` строк diff
   - При превышении — либо отказ, либо автоматическое сокращение

4. **Высокорисковые паттерны** блокируются полностью с ошибкой:
   - Приватные ключи
   - Прямые присваивания паролей

Все маскированные значения заменяются на `*`-символы, оставляя только первую и последнюю букву.

## Хранение истории

Результаты ревью можно сохранять в MongoDB (по паттерну проекта Router→Manager→Storage):

```env
AI_REVIEW_STORAGE__ENABLED=true
AI_REVIEW_STORAGE__COLLECTION_NAME=ai_reviews
```

История сохраняется с полями: `session_id`, `model`, `files_count`, `lines_count`, `wall_time_seconds` (время вызова модели), `prompt_tokens`, `completion_tokens`, `tokens_per_second`, `model_load_seconds`, `prompt_eval_seconds`, `time_to_first_token_seconds`, `provider_total_seconds`, `truncated`, `success`, `nda_status`.

Также создаются JSONL отчеты в `.ai_review_benchmarks/` за текущий день.

## Pre-commit Hook

Модуль можно интегрировать в git pre-commit хук:

```bash
# Добавить в .git/hooks/pre-commit:
#!/bin/bash
RESULT=$(python -m src.ai_review.cli review-staged 2>&1)
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ Pre-commit hook failed:"
    echo "$RESULT"
    exit 1
fi
echo "✅ Pre-check passed"
exit 0
```

Или использовать флаг `--fail-on-high` в команде review-staged (планируется в будущем).

## Лицензия

Этот проект является частью экосистемы **epgu-integration**. Для получения информации о лицензии обратитесь к администратору репозитория.

## Разработка

Если вы хотите добавить новые функции:

1. Добавляйте новые файлы в `src/ai_review/`, следуя существующему стилю
2. Обновляйте `config.py`, если нужны новые переменные окружения
3. Добавляйте тесты в `tests/ai_review/`
4. Для добавления новых команд CLI — редактируйте `cli.py` и добавляйте функцию-обработчик

### Структура тестов (планируется)
- `tests/ai_review/test_stability.py` — golden tests для стабильности ответов
- `tests/ai_review/test_sanitization.py` — тесты защиты НДА
- `tests/ai_review/test_benchmarks.py` — тесты бенчмарков