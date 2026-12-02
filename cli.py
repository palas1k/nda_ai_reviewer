"""Command line interface for the AI code review module.

Provides commands for:
- Reviewing git diffs
- Generating changelogs
- Creating PR/MR templates
- Running benchmarks
- Linting code
"""
import argparse
import asyncio
import json
import subprocess
import sys
from dataclasses import asdict
from functools import lru_cache
from typing import Any, Coroutine, List, Optional, TypeVar

from src.ai_review.config import AIReviewConfig, LinterConfig
from src.ai_review.manager import ReviewManager
from src.ai_review.git_client import (
    get_diff_staged,
    get_diff_last_commit,
    get_commit_message,
    get_commit_info,
    get_diff_stats,
    get_diff_between_commits,
    get_diff_files,
)
from src.ai_review.diff_processor import NDASensitiveDataDetected
from src.ai_review.logger import logger, set_level
from src.ai_review.ai_client import (
    create_ai_client,
    check_endpoint,
    EndpointStatus,
)

_T = TypeVar("_T")


@lru_cache(maxsize=1)
def load_config() -> AIReviewConfig:
    """Load configuration from environment variables (cached per process)."""
    return AIReviewConfig()


async def _check_ollama_health(config: AIReviewConfig) -> bool:
    """Check if Ollama is available before starting review.

    Args:
        config: AIReviewConfig instance

    Returns:
        True if Ollama is healthy, False otherwise.
    """
    client = None
    try:
        client = create_ai_client(config)
        return await client.health_check()
    except Exception as e:
        logger.warning(f"Ollama health check failed: {e}")
        return False
    finally:
        if client is not None:
            await client.close()


async def _async_review_diff(
    diff_text: str,
    file_list: Optional[List[str]],
    config: AIReviewConfig,
    skip_ai: bool = False,
) -> dict:
    """Async helper: run AI review on a diff.

    Args:
        diff_text: The git diff text
        file_list: Optional list of file paths
        config: Configuration instance
        skip_ai: Skip AI model and only run sanitization

    Returns:
        Review result dict
    """
    manager = ReviewManager(config, storage_enabled=False)
    try:
        if skip_ai:
            # Sanitize only, no AI call
            try:
                sanitized = manager.sanitizer.sanitize(diff_text, file_list)
            except NDASensitiveDataDetected as e:
                logger.warning(f"NDA data detected: {e}")
                return {
                    "success": False,
                    "error": f"NDA-sensitive data detected: {e}",
                    "nda_status": "blocked",
                    "skip_ai": True,
                }
            except Exception as e:
                logger.error(f"Sanitization error: {e}")
                return {
                    "success": False,
                    "error": f"Sanitization failed: {e}",
                    "nda_status": "unknown",
                    "skip_ai": True,
                }

            return {
                "success": True,
                "summary": "AI review skipped (--skip-ai). Diff sanitized and checked for NDA data.",
                "issues": [],
                "suggestions": [],
                "kiss_compliant": True,
                "patterns_compliant": True,
                "nda_status": "clear",
                "skip_ai": True,
                "sanitized_lines": len(sanitized),
            }

        try:
            result = await manager.review_diff(diff_text, file_list=file_list)
        except Exception as e:  # pylint: disable=broad-except
            logger.error(f"AI review failed: {e}")
            return {
                "success": False,
                "error": f"AI review failed: {e}",
                "nda_status": "unknown",
            }
        return result
    finally:
        await manager.close()


def _run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run a coroutine to completion using a fresh event loop."""
    return asyncio.run(coro)


def _ensure_ollama_healthy(config: AIReviewConfig) -> bool:
    """Run the Ollama health check and log user-facing status messages."""
    logger.info("🏥 Проверка Ollama...")
    if not _run_async(_check_ollama_health(config)):
        logger.error(
            "❌ Ollama недоступен или модель не установлена. "
            "Проверьте 'ollama serve' и 'ollama list', "
            "или используйте --skip-ai для анализа без ИИ."
        )
        return False
    logger.info("   ✅ Ollama доступен")
    return True


def _print_review_result(result: dict, title: str = "📊 РЕЗУЛЬТАТЫ РЕВЬЮ") -> None:
    """Print a review result in a human-readable form."""
    logger.info("=" * 60)
    logger.info(title)
    logger.info("=" * 60)
    logger.info(f"Успех: {result.get('success', False)}")
    logger.info(f"Краткое описание: {result.get('summary', 'Нет')}")

    if result.get("skip_ai"):
        logger.info(f"📄 Санитизировано строк: {result.get('sanitized_lines', 0)}")
        logger.info("💡 Для полноценного ревью запустите Ollama и повторите команду")

    issues = result.get("issues", [])
    if issues:
        logger.info(f"🔍 Проблемы ({len(issues)}):")
        for issue in issues:
            logger.info(f"  - {issue}")

    suggestions = result.get("suggestions", [])
    if suggestions:
        logger.info(f"💡 Предложения ({len(suggestions)}):")
        for suggestion in suggestions:
            logger.info(f"  - {suggestion}")

    logger.info(f"✅ KISS compliant: {result.get('kiss_compliant', True)}")
    logger.info(f"📐 Паттерны compliant: {result.get('patterns_compliant', True)}")

    nda_status = result.get("nda_status", "unknown")
    if nda_status in ("suspected", "blocked"):
        logger.warning(f"⚠️ NDA статус: {nda_status}")

    if result.get("truncated"):
        logger.warning("⚠️ Ответ модели обрезан по лимиту длины — ревью неполное")

    logger.info(
        f"⏱️ Время: модель {result.get('wall_time_seconds', 0):.2f} сек, "
        f"всего {result.get('total_seconds', 0):.2f} сек"
    )
    tokens_per_second = result.get("metrics", {}).get("tokens_per_second")
    if tokens_per_second:
        logger.info(f"⚡ Скорость: {tokens_per_second:.1f} ток/сек")
    logger.info(f"Session ID: {result.get('session_id', 'N/A')}")


def _run_review_sync(
    diff_text: str,
    file_list: Optional[List[str]],
    config: AIReviewConfig,
    skip_ai: bool = False,
) -> dict:
    """Run the async review helper in a fresh event loop."""
    if not skip_ai:
        logger.info(
            f"⏳ Отправлено в модель {config.model_nda}. "
            f"Ожидание ответа (таймаут {config.timeout:.0f}с)..."
        )
        logger.info(
            "   Первый запуск может занять несколько минут: модель загружается в память.",
        )
    return _run_async(_async_review_diff(diff_text, file_list, config, skip_ai=skip_ai))


def cmd_review_staged(args) -> int:
    """Command: Review staged changes."""
    config = load_config()

    try:
        diff = get_diff_staged()
        if not diff.strip():
            logger.info("✅ Нет staged изменений для ревью")
            return 0

        file_list = get_diff_files(diff)

        logger.info("🔍 Анализ staged изменений...")
        logger.info(f"   Файлов: {len(file_list)}")

        # Show diff stats
        stats = get_diff_stats(diff)
        logger.info(f"   Изменено строк: +{stats['added_lines']}, -{stats['deleted_lines']}")

        # Health check Ollama (unless skip-ai)
        skip_ai = args.skip_ai
        if not skip_ai and not _ensure_ollama_healthy(config):
            return 1

        result = _run_review_sync(diff, file_list, config, skip_ai=skip_ai)
        _print_review_result(result)

        return 0

    except Exception as e:
        logger.error(f"Ошибка при ревью staged изменений: {e}")
        return 1


def cmd_review_last_commit(args) -> int:
    """Command: Review last commit."""
    config = load_config()

    try:
        diff = get_diff_last_commit()
        if not diff.strip():
            logger.info("✅ Нет изменений в последнем коммите")
            return 0

        file_list = get_diff_files(diff)

        logger.info("🔍 Анализ последнего коммита...")
        logger.info(f"   Сообщение: {get_commit_message('HEAD')[:80]}...")

        # Health check Ollama (unless skip-ai)
        skip_ai = args.skip_ai
        if not skip_ai and not _ensure_ollama_healthy(config):
            return 1

        result = _run_review_sync(diff, file_list, config, skip_ai=skip_ai)
        _print_review_result(result, title="📊 РЕЗУЛЬТАТЫ РЕВЬЮ ПОСЛЕДНЕГО КОМИТА")

        return 0

    except Exception as e:
        logger.error(f"Ошибка при ревью последнего коммита: {e}")
        return 1


def cmd_review_branch(args) -> int:
    """Command: Review diff between branches."""
    base_branch = args.base
    head_branch = args.head

    config = load_config()

    try:
        diff = get_diff_between_commits(base_branch, head_branch)
        if not diff.strip():
            logger.info(f"✅ Нет различий между {base_branch} и {head_branch}")
            return 0

        file_list = get_diff_files(diff)

        logger.info(f"🔍 Анализ изменений {base_branch}..{head_branch}...")
        logger.info(f"   База: {base_branch}, Голова: {head_branch}")

        stats = get_diff_stats(diff)
        logger.info(
            f"   Файлов: {stats['file_count']}, "
            f"строк: +{stats['added_lines']}, -{stats['deleted_lines']}"
        )

        # Health check Ollama (unless skip-ai)
        skip_ai = args.skip_ai
        if not skip_ai and not _ensure_ollama_healthy(config):
            return 1

        result = _run_review_sync(diff, file_list, config, skip_ai=skip_ai)
        _print_review_result(result, title="📊 РЕЗУЛЬТАТЫ РЕВЬЮ МЕЖДУ BRANCHES")

        return 0

    except Exception as e:
        logger.error(f"Ошибка при ревью между branch: {e}")
        return 1


def cmd_changelog(args) -> int:
    """Command: Generate changelog."""
    from_date = args.from_ref
    to_date = args.to

    config = load_config()

    try:
        if from_date:
            diff = get_diff_between_commits(from_date, to_date)
        else:
            diff = get_diff_last_commit()

        if not diff.strip():
            logger.info("ℹ️ Нет изменений для changelog")
            return 0

        # Generate simple changelog output
        logger.info("📝 CHANGELOG")
        logger.info("=" * 60)

        # Extract commit messages
        commit_messages = []
        # This is simplified - real implementation would parse git log
        if from_date:
            commit_text = get_commit_info(to_date)
            if commit_text.get("subject"):
                commit_messages.append(commit_text["subject"])

        if not commit_messages:
            # Just show the diff summary
            stats = get_diff_stats(diff)
            logger.info(f"Изменения в {stats['file_count']} файлах")
            logger.info(f"  Добавлено строк: {stats['added_lines']}")
            logger.info(f"  Удалено строк: {stats['deleted_lines']}")
        else:
            for msg in commit_messages:
                logger.info(f"- {msg}")

        return 0

    except Exception as e:
        logger.error(f"Ошибка при генерации changelog: {e}")
        return 1


def cmd_pr_template(args) -> int:
    """Command: Generate PR/MR template."""
    base = args.base
    head = args.head

    try:
        diff = get_diff_between_commits(base, head)
        if not diff.strip():
            logger.info(f"✅ Нет изменений между {base} и {head}")
            return 0

        # Generate PR template
        stats = get_diff_stats(diff)
        template = [
            "=" * 60,
            "ШАБЛОН ПР/MR ЗАПРОСА",
            "=" * 60,
            "",
            "## Что изменено",
            "",
            "```diff",
            f"Изменено файлов: {stats['file_count']}",
            f"Добавлено строк: {stats['added_lines']}",
            f"Удалено строк: {stats['deleted_lines']}",
            "```",
            "",
            "## Краткое описание",
            "",
            "*(Используйте `ai-review review --branch ...` для детального анализа)*",
            "",
            "## Как тестировать",
            "",
            "1. Запустите приложение и проверьте измененные функции",
            "2. Запустите существующие тесты: `make test`",
            "3. Проверьте статический анализ: `make lint`",
            "",
            "## Риски",
            "",
            "-",
            "",
            "## Чек-лист",
            "",
            "- [ ] Протестированы измененные функции",
            "- [ ] Обновлена документация при необходимости",
            "- [ ] Запущен линтер: `ruff check`",
            "- [ ] Пройдены все тесты",
        ]
        logger.info("\n".join(template))

        return 0

    except Exception as e:
        logger.error(f"Ошибка при генерации шаблона PR: {e}")
        return 1


def cmd_bench(args) -> int:
    """Command: Run benchmarks."""
    config = load_config()
    model = config.model_nda

    # Number of repetitions
    repeat = args.repeat

    # Get diff to review
    diff = get_diff_staged()
    if not diff.strip():
        logger.info("ℹ️ Нет staged изменений для бенчмарка")
        logger.info("Используйте: ai-review review --staged")
        return 0

    file_list = get_diff_files(diff)

    logger.info("🏎️ Запуск бенчмарка")
    logger.info(f"   Модель: {model}")
    logger.info(f"   Файлов: {len(file_list)}")
    logger.info(f"   Повторений: {repeat}")

    results = []
    for i in range(repeat):
        logger.info(f"--- Прогон #{i + 1}/{repeat} ---")

        # The manager owns the benchmark session: it starts and finishes it
        # and returns session_id/wall_time_seconds in the result.
        result = _run_review_sync(diff, file_list, config)
        results.append(result)

        logger.info(f"   Время: {result.get('wall_time_seconds', 0):.2f} сек")
        logger.info(f"   Успех: {result.get('success', False)}")
        logger.info(f"   NDA: {result.get('nda_status', 'unknown')}")
        metrics = result.get("metrics", {})
        if metrics.get("tokens_per_second"):
            logger.info(f"   Скорость: {metrics['tokens_per_second']:.1f} ток/сек")
        if metrics.get("time_to_first_token_seconds") is not None:
            logger.info(f"   TTFT: {metrics['time_to_first_token_seconds']:.2f} сек")
        if result.get("truncated"):
            logger.warning("   ⚠️ Ответ обрезан по лимиту длины")
        logger.info(f"   Session: {result.get('session_id', 'N/A')}")

    # Summary is computed from this run only, not from historical JSONL files.
    logger.info("--- СРЕДНИЙ БЕНЧМАРК ---")
    timed = [r for r in results if r.get("wall_time_seconds") is not None]
    if timed:
        avg_latency = sum(r["wall_time_seconds"] for r in timed) / len(timed)
        success_rate = sum(1 for r in results if r.get("success", False)) / len(results)
        logger.info(f"Среднее время (модель): {avg_latency:.2f} сек")
        logger.info(f"Процент успеха: {success_rate * 100:.1f}%")

    return 0


def cmd_lint(args) -> int:
    """Command: Run linters (ruff, mypy)."""
    lint_config = LinterConfig()

    ruff_enabled = lint_config.ruff_enabled
    mypy_enabled = lint_config.mypy_enabled
    ruff_args = lint_config.ruff_args.split() if lint_config.ruff_args else []
    mypy_args = lint_config.mypy_args.split() if lint_config.mypy_args else []

    exit_code = 0

    if ruff_enabled:
        logger.info("🔍 Запуск ruff...")
        try:
            result = subprocess.run(
                ["ruff", "check"] + ruff_args + ["src/ai_review/"],
                capture_output=True,
                text=True,
            )
            logger.info(result.stdout)
            if result.stderr:
                logger.info("stderr:")
                logger.info(result.stderr)
            if result.returncode != 0:
                logger.warning(f"⚠️ ruff нашел {len(result.stdout.splitlines())} проблем")
                exit_code = 1
        except FileNotFoundError:
            logger.warning("⚠️ ruff не установлен, пропускаем")

    if mypy_enabled:
        logger.info("🔍 Запуск mypy...")
        try:
            result = subprocess.run(
                ["mypy"] + mypy_args + ["src/ai_review/"],
                capture_output=True,
                text=True,
            )
            logger.info(result.stdout)
            if result.stderr:
                logger.info("stderr:")
                logger.info(result.stderr)
            if result.returncode != 0:
                logger.warning("⚠️ mypy нашел ошибки")
                exit_code = 1
        except FileNotFoundError:
            logger.warning("⚠️ mypy не установлен, пропускаем")

    return exit_code


async def _collect_endpoint_statuses(
    config: AIReviewConfig, check_all: bool,
) -> List[EndpointStatus]:
    """Probe the current AI endpoint (and trusted ones when check_all is set)."""
    statuses: List[EndpointStatus] = [
        await check_endpoint(
            url=config.base_url or config.default_ollama_url,
            provider=config.provider,
            model=config.model_nda,
            timeout=config.endpoint_check_timeout,
            name="current",
        )
    ]

    if check_all:
        for endpoint in config.get_trusted_endpoints():
            statuses.append(
                await check_endpoint(
                    url=endpoint,
                    provider=config.provider,
                    model=config.model_nda,
                    timeout=config.endpoint_check_timeout,
                    name=endpoint,
                )
            )

    return statuses


def cmd_endpoints(args) -> int:
    """Command: list configured AI endpoints and probe their availability."""
    config = load_config()
    statuses = _run_async(_collect_endpoint_statuses(config, args.check_all))

    if args.json:
        print(json.dumps([asdict(s) for s in statuses], ensure_ascii=False, indent=2))
    else:
        logger.info("🤖 AI endpoints и сервисы доверия:")
        logger.info(f"   Провайдер по умолчанию: {config.provider}")
        for status in statuses:
            mark = "✅ OK  " if status.ok else "❌ FAIL"
            latency = f"{status.latency_ms} ms" if status.latency_ms is not None else "—"
            logger.info(
                f"  {mark}  {status.name} [{status.provider}] {status.url} "
                f"model={status.model or '—'} latency={latency}"
            )
            if status.error:
                logger.info(f"         ошибка: {status.error}")

    return 0 if all(s.ok for s in statuses) else 1


def main() -> int:
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        prog="ai-review",
        description="Локальный код-ревью с локальной ИИ-моделью (Ollama)",
        epilog="Все данные остаются на вашем компьютере, ничего не уходит в сеть по умолчанию.",
    )

    subparsers = parser.add_subparsers(dest="command", help="Доступные команды")

    # Review staged changes
    review_staged_parser = subparsers.add_parser(
        "review-staged",
        help="Проанализировать staged изменения (для pre-commit хука)",
    )
    review_staged_parser.add_argument(
        "--skip-ai",
        action="store_true",
        default=False,
        help="Пропустить вызов ИИ, только санитизация diff",
    )
    review_staged_parser.set_defaults(func=cmd_review_staged)

    # Review last commit
    review_last_parser = subparsers.add_parser(
        "review-last",
        help="Проанализировать diff последнего коммита",
    )
    review_last_parser.add_argument(
        "--skip-ai",
        action="store_true",
        default=False,
        help="Пропустить вызов ИИ, только санитизация diff",
    )
    review_last_parser.set_defaults(func=cmd_review_last_commit)

    # Review between branches
    review_branch_parser = subparsers.add_parser(
        "review-branch",
        help="Проанализировать diff между двумя branch",
    )
    review_branch_parser.add_argument("--base", default="develop", help="Базовый branch")
    review_branch_parser.add_argument("--head", default="HEAD", help="Головной branch")
    review_branch_parser.add_argument(
        "--skip-ai",
        action="store_true",
        default=False,
        help="Пропустить вызов ИИ, только санитизация diff",
    )
    review_branch_parser.set_defaults(func=cmd_review_branch)

    # Changelog
    changelog_parser = subparsers.add_parser(
        "changelog",
        help="Сгенерировать changelog",
    )
    changelog_parser.add_argument("--from", dest="from_ref", help="Начальная дата/тег")
    changelog_parser.add_argument("--to", default="HEAD", help="Конечная дата/тег")
    changelog_parser.set_defaults(func=cmd_changelog)

    # PR template
    pr_parser = subparsers.add_parser(
        "pr-template",
        help="Сгенерировать шаблон PR/MR описания",
    )
    pr_parser.add_argument("--base", default="develop", help="Базовый branch")
    pr_parser.add_argument("--head", default="feature/branch", help="Фетча-ветка")
    pr_parser.set_defaults(func=cmd_pr_template)

    # Benchmarks
    bench_parser = subparsers.add_parser(
        "bench",
        help="Запуск бенчмарков производительности",
    )
    bench_parser.add_argument("--repeat", "-r", type=int, default=1, help="Количество повторений")
    bench_parser.set_defaults(func=cmd_bench)

    # Lint
    lint_parser = subparsers.add_parser(
        "lint",
        help="Запуск линтеров (ruff, mypy)",
    )
    lint_parser.set_defaults(func=cmd_lint)

    # Endpoints health check
    endpoints_parser = subparsers.add_parser(
        "endpoints",
        help="Показать AI-эндпоинты и проверить их доступность",
    )
    endpoints_parser.add_argument(
        "--check-all",
        action="store_true",
        default=False,
        help="Проверить все trusted endpoint'ы из AI_REVIEW__TRUSTED_ENDPOINTS",
    )
    endpoints_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Вывод в формате JSON",
    )
    endpoints_parser.set_defaults(func=cmd_endpoints)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Set log level from config
    config = load_config()
    log_level = config.log_level
    set_level(log_level)

    # Run the command
    result = args.func(args)

    return result


if __name__ == "__main__":
    sys.exit(main())
