"""
Evaluator class for unified MIDI loop generation testing across models.

This module provides a flexible evaluation framework that can:
- Test named cases across multiple models
- Support async execution for cloud providers and sync for local (Ollama)
- Save structured results including MIDI files, chat history, and test results
"""

import asyncio
import hashlib
import json
import logging
import time
import traceback
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import distribution
from pathlib import Path
from uuid import uuid4

import conductor_core
from conductor_core import (
    EngineConfig,
    GenerationFailure,
    GenerationRequest,
    LoopGenerationEngine,
    ProviderId,
    VariationGenerationRequest,
    validate_variation_count,
)
from conductor_core.errors import ProviderRateLimitError
from conductor_core.models import Loop
from conductor_core.music import get_model_info
from conductor_core.providers import ollama as ollama_api
from mido import MidiFile
from rich.console import Console
from rich.live import Live
from rich.table import Table

from conductor_eval.cases import (
    AVAILABLE_TESTS,
    SCHEMA_VERSION,
    EvaluationCase,
    validate_cases,
)
from conductor_eval.outcomes import get_overall_status
from conductor_eval.paths import get_evaluations_dir

DIRECT_EVALUATION_CONFIRMATION = "RUN CLOUD EVALUATION"


class UnsavedLoopError(RuntimeError):
    """Core generated a valid loop but could not convert or save it.

    The request still ran, so this keeps the loop, messages and cost for the
    record. Loops from a variation batch share the batch's messages and cost.
    """

    def __init__(
        self, detail: str, loop: Loop, messages: list[dict], cost: float | None
    ):
        super().__init__(f"Loop could not be saved: {detail}")
        self.loop = loop
        self.messages = messages
        self.cost = cost


class VariationBatchError(RuntimeError):
    """Core returned a variation batch without loops because the count was wrong.

    The request still ran, so this keeps its messages and cost for the record.
    """

    def __init__(self, detail: str, messages: list[dict], cost: float | None):
        super().__init__(f"Variation batch failed: {detail}")
        self.messages = messages
        self.cost = cost


class EvalEngineAdapter:
    """Translate evaluation tasks into Conductor Core generation requests.

    Core owns provider routing, loop parsing, MIDI conversion, and generation
    artifact persistence. Eval only loads the Core-produced MIDI so it can run
    checks and copy the result into the evaluation report layout.
    """

    def __init__(
        self,
        artifact_root: str | Path,
        engine: LoopGenerationEngine | None = None,
        prompt_override: str | None = None,
    ):
        self.artifact_root = Path(artifact_root)
        self.engine = engine or LoopGenerationEngine(
            config=EngineConfig.from_defaults(
                artifact_root=self.artifact_root, prompt_override=prompt_override
            )
        )

    def generate(
        self,
        *,
        description: str,
        key: str,
        scale: str,
        model: str,
        provider: ProviderId,
        temperature: float,
        use_thinking: bool,
        effort: str | None,
        ollama_num_ctx: int | None = None,
    ) -> tuple[MidiFile, list[dict], float | None]:
        """Generate one loop and return its MIDI, messages and cost.

        Raises UnsavedLoopError when Core returns a loop it could not save.
        """
        core_result = self.engine.generate(
            GenerationRequest(
                key=key,
                scale=scale,
                description=description,
                model=model,
                provider=provider,
                temperature=temperature,
                use_thinking=use_thinking,
                effort=effort or "low",
                render_audio=False,
                ollama_num_ctx=ollama_num_ctx,
            )
        )
        if isinstance(core_result, GenerationFailure):
            error = core_result.error
            raise UnsavedLoopError(
                f"{type(error).__name__}: {error}",
                core_result.loop,
                core_result.messages,
                core_result.cost,
            ) from error
        return MidiFile(core_result.midi_path), core_result.messages, core_result.cost

    def generate_variations(
        self,
        *,
        description: str,
        key: str,
        scale: str,
        model: str,
        provider: ProviderId,
        count: int,
        temperature: float,
        use_thinking: bool,
        effort: str | None,
        ollama_num_ctx: int | None = None,
    ) -> tuple[
        list[tuple[MidiFile | UnsavedLoopError, Loop]], list[dict], float | None
    ]:
        """Generate one Core variation batch.

        Returns each loop's MIDI and JSON in provider order, the batch messages,
        and the batch cost. A loop Core could not save has an UnsavedLoopError in
        place of its MIDI. Raises VariationBatchError when the provider returned
        the wrong number of variations, because Core keeps no loops from it.
        """
        batch = self.engine.generate_variations(
            VariationGenerationRequest(
                key=key,
                scale=scale,
                description=description,
                model=model,
                provider=provider,
                count=count,
                temperature=temperature,
                use_thinking=use_thinking,
                effort=effort or "low",
                render_audio=False,
                ollama_num_ctx=ollama_num_ctx,
            )
        )
        messages, cost = batch.metadata.messages, batch.metadata.cost
        if not batch.items and not batch.failures:
            detail = batch.diagnostic.message if batch.diagnostic else batch.status
            raise VariationBatchError(detail, messages, cost)
        loops: dict[int, tuple[MidiFile | UnsavedLoopError, Loop]] = {
            item.index: (MidiFile(item.generation.midi_path), item.loop)
            for item in batch.items
        }
        for failure in batch.failures:
            error = UnsavedLoopError(failure.message, failure.loop, messages, cost)
            loops[failure.index] = (error, failure.loop)
        return [loops[index] for index in sorted(loops)], messages, cost


def _get_core_build() -> tuple[str, str | None]:
    """Return the installed Core version and its Git commit.

    The commit is None when Core's exact code is unknown: the install metadata
    has no commit, such as for a local editable install, or Python imported Core
    from somewhere else, such as a copy on PYTHONPATH.
    """
    core = distribution("conductor-core")
    # Damaged metadata gives None, or KeyError once Python drops the implicit None.
    try:
        version = core.version
    except KeyError:
        version = None
    if not version:
        raise RuntimeError(
            "Can't read the installed conductor-core version; reinstall it"
        )
    installed = Path(core.locate_file("conductor_core/__init__.py"))
    if Path(conductor_core.__file__).resolve() != installed.resolve():
        return version, None
    try:
        # Installers write direct_url.json for Git and local installs (PEP 610).
        direct_url = json.loads(core.read_text("direct_url.json") or "{}")
        commit = direct_url["vcs_info"]["commit_id"]
    except (ValueError, KeyError, TypeError):
        commit = None
    return version, commit


def confirm_direct_evaluation(input_func=None) -> bool:
    """
    Confirm before running the expensive direct-execution evaluation.

    Args:
        input_func: Reads the reply. Defaults to ``input``; EOF counts as a refusal.

    Returns:
        bool: True when the exact confirmation phrase is entered.
    """
    if input_func is None:
        input_func = input

    print(
        "WARNING: This direct evaluator run starts a broad cloud evaluation "
        "across multiple paid providers."
    )
    print("It may be slow and may incur API costs.")
    try:
        response = input_func(f"Type {DIRECT_EVALUATION_CONFIRMATION!r} to continue: ")
    except EOFError:
        response = ""

    if response != DIRECT_EVALUATION_CONFIRMATION:
        print("Aborted. No evaluator was created and no provider calls were made.")
        return False

    return True


class Evaluator:
    """Evaluate explicit musical cases across models, roots and reasoning modes."""

    MAX_CLOUD_CONCURRENCY = 4
    AVAILABLE_TESTS = AVAILABLE_TESTS

    @staticmethod
    def _has_substantive_evidence(test_name: str, test_result: dict) -> bool:
        """Return whether a completed check examined enough evidence to be eligible."""
        if test_name in {"scale", "duration"}:
            return test_result.get("total", 0) > 0
        if test_name in {"monophony", "polyphony"}:
            return test_result.get("total_notes", 0) > 0
        if test_name == "chord_progression":
            return bool(test_result.get("bars"))
        if test_name == "harmonic_rhythm":
            return bool(test_result.get("expected_onsets"))
        if test_name == "chord_event_positions":
            return bool(test_result.get("expected_positions"))
        if test_name in {"chord_spans", "chord_roll"}:
            return test_result.get("total_notes", 0) > 0
        if test_name == "chord_release":
            return test_result.get("total", 0) > 0
        return False

    @staticmethod
    def _is_overall_eligible(test_results: dict) -> bool:
        """Return whether a result belongs in an overall pass-rate denominator."""
        return test_results.get("overall_status") in {"passed", "failed"}

    def __init__(
        self,
        output_dir: str | Path | None = None,
        temperature: float = 0.0,
    ):
        """
        Initialize the Evaluator.

        Args:
            output_dir: Base directory for all evaluation outputs. Defaults to
                the ``evaluations`` subdirectory in Eval's data directory.
            temperature: Default temperature for generation.
        """
        self.output_dir = (
            get_evaluations_dir() if output_dir is None else Path(output_dir)
        )
        self.temperature = temperature
        self.console = Console(force_terminal=True)
        self.model_info = get_model_info()

    @staticmethod
    def _create_run_logger(
        run_path: Path, run_id: str
    ) -> tuple[logging.Logger, logging.Handler]:
        """Create an isolated file logger for one evaluation run."""
        logger = logging.Logger(f"{__name__}.run.{run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False

        file_handler = logging.FileHandler(run_path / "run.log", encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(file_handler)
        return logger, file_handler

    @staticmethod
    def _close_run_logger(logger: logging.Logger, handler: logging.Handler) -> None:
        """Flush and release the file handler owned by one evaluation run."""
        handler.flush()
        logger.removeHandler(handler)
        handler.close()

    @staticmethod
    def _format_traceback(error: Exception) -> str:
        """Return traceback locations without exception text or source content."""
        return "\n".join(
            f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}'
            for frame in traceback.extract_tb(error.__traceback__)
        )

    def evaluate(
        self,
        cases: list[EvaluationCase],
        roots: list[str],
        models: str | list[str] = "all",
        run_name: str | None = None,
        test_reasoning: bool = False,
        max_cloud_concurrency: int = MAX_CLOUD_CONCURRENCY,
        prompt_override: str | None = None,
        batch_size: int | None = None,
        ollama_num_ctx: int | None = None,
    ) -> dict:
        """
        Run evaluation across all specified combinations.

        Args:
            cases: Named prompts with explicit expectations and optional scales.
            roots: List of root notes to test (e.g., ["C", "D", "F#"]).
            models: "all", a provider ("openai", "anthropic", "google" or "ollama"),
                one model name, or a list of model names.
            run_name: Name for this evaluation run (used in output directory). Required.
            test_reasoning: If True, test all thinking modes and effort levels for compatible models.
            max_cloud_concurrency: Maximum simultaneous requests to each cloud provider.
            prompt_override: Optional system prompt passed to Core for every task in
                the run. When None, Core uses its default loop prompt, or its
                default variation prompt when batch_size is set.
            batch_size: When set (2 to 8), each task asks Core for one variation
                batch of this many loops and scores every loop as its own result.
            ollama_num_ctx: Context window, in tokens, that Core requests for
                Ollama models. When None, Ollama picks the window itself (4096
                on a 12 GB GPU), which can cut off variation batches. Cloud
                models ignore it.

        Returns:
            dict: Summary of evaluation results.

        Raises:
            ValueError: If run_name is not provided, cases are invalid, models
                names an unknown model or provider, max_cloud_concurrency is not a
                positive integer, prompt_override is blank, batch_size is outside
                2 to 8, or ollama_num_ctx is zero or negative.
            TypeError: If batch_size or ollama_num_ctx is not an integer.
            RuntimeError: If the installed conductor-core version can't be read.
        """
        if run_name is None:
            raise ValueError("run_name is required")
        if (
            isinstance(max_cloud_concurrency, bool)
            or not isinstance(max_cloud_concurrency, int)
            or max_cloud_concurrency <= 0
        ):
            raise ValueError("max_cloud_concurrency must be a positive integer")
        # Core silently uses its default prompt for "", and would send a
        # whitespace-only string as-is; either way config.json would mislabel the run.
        if prompt_override is not None and (
            not isinstance(prompt_override, str) or not prompt_override.strip()
        ):
            raise ValueError("prompt_override must be None or a non-empty string")
        if batch_size is not None:
            validate_variation_count(batch_size)
        # Checked here, matching Core's errors, so a bad value fails before the
        # run instead of on every task.
        if ollama_num_ctx is not None:
            if isinstance(ollama_num_ctx, bool) or not isinstance(ollama_num_ctx, int):
                raise TypeError("ollama_num_ctx must be None or an integer")
            if ollama_num_ctx <= 0:
                raise ValueError("ollama_num_ctx must be positive")

        cases = validate_cases(cases)
        core_version, core_commit = _get_core_build()

        run_path, run_id, timestamp = self._create_run_directory(run_name)
        logger, handler = self._create_run_logger(run_path, run_id)

        try:
            # Resolve models to (provider, model) tuples.
            resolved_models = self._resolve_models(models, logger)

            # Save configuration
            config = {
                "run_id": run_id,
                "run_name": run_name,
                "timestamp": timestamp,
                "schema_version": SCHEMA_VERSION,
                "core_version": core_version,
                "core_commit": core_commit,
                "cases": [asdict(case) for case in cases],
                "roots": roots,
                "models": [(p, m) for p, m in resolved_models],
                "test_reasoning": test_reasoning,
                "temperature": self.temperature,
                "max_cloud_concurrency": max_cloud_concurrency,
                "batch_size": batch_size,
                "ollama_num_ctx": ollama_num_ctx,
                "prompt_override_used": prompt_override is not None,
                "prompt_override_sha256": (
                    hashlib.sha256(prompt_override.encode("utf-8")).hexdigest()[:12]
                    if prompt_override is not None
                    else None
                ),
            }
            with (run_path / "config.json").open("w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            if prompt_override is not None:
                # Exact bytes, so the file hashes to prompt_override_sha256.
                (run_path / "prompt_override.txt").write_bytes(
                    prompt_override.encode("utf-8")
                )

            # Generate all task combinations
            tasks = self._generate_tasks(
                cases=cases,
                roots=roots,
                resolved_models=resolved_models,
                test_reasoning=test_reasoning,
            )
            for task in tasks:
                if batch_size is not None:
                    task["batch_size"] = batch_size
                task["ollama_num_ctx"] = ollama_num_ctx
            logger.info(
                "Starting evaluation '%s' with %d total tasks", run_name, len(tasks)
            )

            # Separate async and sync tasks
            async_tasks = [t for t in tasks if self._is_async_provider(t["provider"])]
            sync_tasks = [
                t for t in tasks if not self._is_async_provider(t["provider"])
            ]

            all_results = []

            # Run async tasks (cloud providers)
            if async_tasks:
                async_results = asyncio.run(
                    self._run_async_batch(
                        async_tasks,
                        run_path,
                        logger,
                        max_cloud_concurrency,
                        prompt_override,
                    )
                )
                all_results.extend(async_results)

            # Run sync tasks (Ollama)
            if sync_tasks:
                sync_results = self._run_sync_batch(
                    sync_tasks, run_path, logger, prompt_override
                )
                all_results.extend(sync_results)

            # Generate and save summary
            summary = self._generate_summary(all_results, config)
            with (run_path / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            logger.info("Evaluation complete. Results saved to %s", run_path)
            return summary
        except Exception as error:
            logger.error(
                "Evaluation failed: run_path=%s error_type=%s\nTraceback:\n%s",
                run_path,
                type(error).__name__,
                self._format_traceback(error),
            )
            raise
        finally:
            self._close_run_logger(logger, handler)

    def run_tests(
        self,
        midi_data: MidiFile,
        root: str,
        scale: str,
        test_params: dict[str, dict],
    ) -> dict:
        """Grade one loop using the case's explicit checks and mandatory scale."""
        unknown = set(test_params) - self.AVAILABLE_TESTS.keys()
        if unknown:
            raise ValueError("Unknown tests: " + ", ".join(sorted(unknown)))

        results = {}
        for name, params in {"scale": {}, **test_params}.items():
            if name in {"scale", "chord_progression"}:
                params = {**params, "root": root, "scale": scale}
            try:
                result = self.AVAILABLE_TESTS[name](midi_data, **params)
                eligible = self._has_substantive_evidence(name, result)
                passed = eligible and result.get("passed", result.get("incorrect") == 0)
                results[name] = {
                    **result,
                    "params": params,
                    "ran": True,
                    "eligible": eligible,
                    "passed": passed,
                    "status": "passed"
                    if passed
                    else "failed"
                    if eligible
                    else "ineligible",
                }
            except Exception as error:
                results[name] = {
                    "params": params,
                    "ran": False,
                    "eligible": False,
                    "passed": False,
                    "status": "check_error",
                    "error": str(error),
                }

        statuses = {check["status"] for check in results.values()}
        # A known failure still counts when a different check lacks evidence.
        results["overall_status"] = next(
            status
            for status in ("check_error", "failed", "ineligible", "passed")
            if status in statuses
        )
        results["overall_pass"] = results["overall_status"] == "passed"
        return results

    def _resolve_models(
        self, models: str | list[str], logger: logging.Logger
    ) -> list[tuple[str, str]]:
        """
        Resolve model specification to (provider, model_name) tuples.

        Args:
            models: "all" | provider name | model name | list of model names

        Returns:
            list: List of (provider, model_name) tuples

        Raises:
            ValueError: If any name is not in Core's catalog or installed in Ollama.
        """
        resolved = []
        unknown = []

        if isinstance(models, str):
            models_lower = models.lower()
            if models_lower == "all":
                # OpenAI, Anthropic and Google models from Core's catalog
                for provider in ["OpenAI", "Anthropic", "Google"]:
                    if provider in self.model_info["models"]:
                        resolved.extend(
                            (provider, model)
                            for model in self.model_info["models"][provider]
                        )
                # All Ollama models
                resolved.extend(
                    ("Ollama", model) for model in self._discover_ollama_models()
                )

            elif models_lower == "openai":
                resolved.extend(
                    ("OpenAI", model) for model in self.model_info["models"]["OpenAI"]
                )

            elif models_lower == "anthropic":
                resolved.extend(
                    ("Anthropic", model)
                    for model in self.model_info["models"]["Anthropic"]
                )

            elif models_lower == "google":
                resolved.extend(
                    ("Google", model) for model in self.model_info["models"]["Google"]
                )

            elif models_lower == "ollama":
                resolved.extend(
                    ("Ollama", model) for model in self._discover_ollama_models()
                )

            else:
                # Assume it's a single model name
                provider = self._get_provider(models)
                if provider:
                    resolved.append((provider, models))
                else:
                    unknown.append(models)

        elif isinstance(models, list):
            for model in models:
                provider = self._get_provider(model)
                if provider:
                    resolved.append((provider, model))
                else:
                    unknown.append(model)

        if unknown:
            raise ValueError(
                f"Unknown model or provider: {', '.join(map(repr, unknown))}. Local "
                "models need a running Ollama server and their full installed name, "
                "such as 'llama3.2:1b'."
            )
        return resolved

    @staticmethod
    def _discover_ollama_models() -> list[str]:
        """Return locally available Ollama models, or none when discovery is unavailable."""
        try:
            return list(ollama_api.get_model_list())
        except Exception:
            return []

    def _get_provider(self, model: str) -> str:
        """
        Determine provider for a given model name.

        Args:
            model: Model name string

        Returns:
            str: Provider name or None if not found
        """
        # Check cloud providers first
        for provider in ["OpenAI", "Anthropic", "Google"]:
            if (
                provider in self.model_info["models"]
                and model in self.model_info["models"][provider]
            ):
                return provider

        if model in self._discover_ollama_models():
            return "Ollama"

        return None

    def _is_async_provider(self, provider: str) -> bool:
        """
        Return True if provider should use async execution.

        Args:
            provider: Provider name

        Returns:
            bool: True for cloud providers, False for Ollama
        """
        return provider in ["OpenAI", "Anthropic", "Google"]

    def _get_model_capabilities(self, provider: str, model: str) -> dict:
        """
        Get thinking/effort capabilities for a model.

        Args:
            provider: Provider name
            model: Model name

        Returns:
            dict: Capabilities including extended_thinking, etc.
        """
        if provider == "Ollama":
            return {"extended_thinking": False, "effort_options": []}

        if (
            provider in self.model_info["models"]
            and model in self.model_info["models"][provider]
        ):
            return self.model_info["models"][provider][model]

        return {"extended_thinking": False, "effort_options": []}

    def _generate_tasks(
        self,
        cases: list[EvaluationCase],
        roots: list[str],
        resolved_models: list[tuple[str, str]],
        test_reasoning: bool,
    ) -> list[dict]:
        """Expand each case across its selected scales and run dimensions."""
        tasks = []

        for case in cases:
            prompt = case.prompt
            for root in roots:
                for scale in case.scales:
                    full_prompt = f"{prompt} in {root} {scale}"

                    for provider, model in resolved_models:
                        variations = self._generate_variations(
                            model=model,
                            provider=provider,
                            test_reasoning=test_reasoning,
                        )

                        tasks.extend(
                            {
                                "provider": provider,
                                "model": model,
                                "original_prompt": prompt,
                                "full_prompt": full_prompt,
                                "root": root,
                                "scale": scale,
                                "use_thinking": variation["use_thinking"],
                                "effort": variation["effort"],
                                "variation_name": variation["name"],
                                "case_name": case.name,
                                "test_params": deepcopy(case.test_params),
                            }
                            for variation in variations
                        )

        occurrences: dict[str, int] = {}
        for task in tasks:
            fingerprint = self._task_fingerprint(task)
            occurrence = occurrences.get(fingerprint, 0) + 1
            occurrences[fingerprint] = occurrence
            task["task_id"] = (
                f"task-{self._sanitize_filename(task['original_prompt'], max_len=32)}-"
                f"{fingerprint[:16]}-{occurrence}"
            )

        return tasks

    def _generate_variations(
        self, model: str, provider: str, test_reasoning: bool
    ) -> list[dict]:
        """
        Generate all config variations to test for a model.

        Args:
            model: Model name
            provider: Provider name
            test_reasoning: Whether to test reasoning variations

        Returns:
            list: List of variation config dictionaries
        """
        variations = []
        capabilities = self._get_model_capabilities(provider, model)
        supports_thinking = capabilities.get("extended_thinking", False)
        effort_options = capabilities.get("effort_options", [])

        if test_reasoning and supports_thinking:
            # Models with effort levels run once per level.
            if (provider == "OpenAI" and supports_thinking) or (
                provider in ["Anthropic", "Google"] and effort_options
            ):
                variations.extend(
                    {
                        "use_thinking": True,
                        "effort": effort,
                        "name": effort,
                    }
                    for effort in effort_options
                )
            # For Anthropic/Google with a reasoning toggle but no effort options.
            elif provider in ["Anthropic", "Google"]:
                variations.append(
                    {
                        "use_thinking": False,
                        "effort": None,
                        "name": "standard",
                    }
                )
                variations.append(
                    {
                        "use_thinking": True,
                        "effort": None,
                        "name": "w_reasoning",
                    }
                )
            else:
                variations.append(
                    {
                        "use_thinking": False,
                        "effort": None,
                        "name": "standard",
                    }
                )
        else:
            # No reasoning testing: use the default effort for effort-based models.
            if (supports_thinking and provider == "OpenAI") or (
                effort_options and provider in ["Anthropic", "Google"]
            ):
                variations.append(
                    {
                        "use_thinking": True,
                        "effort": effort_options[0],
                        "name": effort_options[0],
                    }
                )
            else:
                variations.append(
                    {
                        "use_thinking": False,
                        "effort": None,
                        "name": "standard",
                    }
                )

        return variations

    async def _run_async_batch(
        self,
        tasks: list[dict],
        run_path: Path,
        logger: logging.Logger,
        max_cloud_concurrency: int = MAX_CLOUD_CONCURRENCY,
        prompt_override: str | None = None,
    ) -> list[dict]:
        """
        Run cloud tasks with an independent concurrency cap for each provider.

        Args:
            tasks: List of task dictionaries
            run_path: Path to save results
            logger: Run logger for task failures
            max_cloud_concurrency: Maximum simultaneous tasks per provider
            prompt_override: Optional system prompt passed to Core

        Returns:
            list: List of result dictionaries
        """
        providers = {task["provider"] for task in tasks}
        semaphores = {
            provider: asyncio.Semaphore(max_cloud_concurrency) for provider in providers
        }

        results = []
        total_tasks = sum(task.get("batch_size") or 1 for task in tasks)

        # Create live table for progress
        table = Table(title="Evaluation Progress")
        table.add_column("Provider")
        table.add_column("Model")
        table.add_column("Variation")
        table.add_column("Progress")
        table.add_column("Pass Rate")
        table.add_column("Avg Latency")
        table.add_column("Avg Cost")

        async def run_single_task(task: dict) -> list[dict]:
            provider = task["provider"]
            async with semaphores[provider]:
                return await asyncio.to_thread(
                    self._run_task,
                    task=task,
                    run_path=run_path,
                    logger=logger,
                    prompt_override=prompt_override,
                )

        with Live(table, console=self.console, refresh_per_second=2) as live:
            # Create all async tasks
            async_tasks = [run_single_task(t) for t in tasks]

            # Refresh the table as each task finishes
            for coro in asyncio.as_completed(async_tasks):
                results.extend(await coro)

                # Update table
                new_table = Table(
                    title=f"Evaluation Progress ({len(results)}/{total_tasks})"
                )
                new_table.add_column("Provider")
                new_table.add_column("Model")
                new_table.add_column("Eligible")
                new_table.add_column("Pass Rate")
                new_table.add_column("Avg Latency")
                new_table.add_column("Avg Cost")

                # Aggregate stats by model
                stats = {}
                for r in results:
                    key = (r["provider"], r["model"])
                    s = stats.setdefault(
                        key,
                        {
                            "eligible": 0,
                            "passed": 0,
                            "latency_sum": 0.0,
                            "latency_count": 0,
                            "cost_sum": 0.0,
                            "cost_count": 0,
                        },
                    )
                    test_results = r.get("tests", {})
                    if self._is_overall_eligible(test_results):
                        s["eligible"] += 1
                    if test_results.get("overall_pass", False):
                        s["passed"] += 1
                    latency = r.get("metrics", {}).get("api_latency")
                    if latency is not None:
                        s["latency_sum"] += latency
                        s["latency_count"] += 1
                    cost = r.get("metrics", {}).get("cost")
                    if cost is not None:
                        s["cost_sum"] += cost
                        s["cost_count"] += 1

                for (provider, model), s in stats.items():
                    pass_rate = (
                        s["passed"] / s["eligible"] * 100 if s["eligible"] else 0
                    )
                    avg_latency = (
                        s["latency_sum"] / s["latency_count"]
                        if s["latency_count"]
                        else None
                    )
                    avg_cost = (
                        s["cost_sum"] / s["cost_count"] if s["cost_count"] else None
                    )
                    new_table.add_row(
                        provider,
                        model,
                        str(s["eligible"]),
                        f"{pass_rate:.1f}%",
                        f"{avg_latency:.2f}s" if avg_latency is not None else "N/A",
                        f"${avg_cost:.4f}" if avg_cost is not None else "N/A",
                    )

                live.update(new_table)

        return results

    def _run_sync_batch(
        self,
        tasks: list[dict],
        run_path: Path,
        logger: logging.Logger,
        prompt_override: str | None = None,
    ) -> list[dict]:
        """
        Run tasks synchronously (for Ollama).

        Args:
            tasks: List of task dictionaries
            run_path: Path to save results
            logger: Run logger for task failures
            prompt_override: Optional system prompt passed to Core

        Returns:
            list: List of result dictionaries
        """
        # Sort tasks by model to minimize GPU memory swaps
        tasks = sorted(tasks, key=lambda t: t["model"])

        results = []
        total_tasks = sum(task.get("batch_size") or 1 for task in tasks)

        table = Table(title="Ollama Evaluation Progress")
        table.add_column("Model")
        table.add_column("Progress")
        table.add_column("Pass Rate")
        table.add_column("Avg Latency")

        with Live(table, console=self.console, refresh_per_second=2) as live:
            for task in tasks:
                results.extend(self._run_task(task, run_path, logger, prompt_override))

                # Update table
                new_table = Table(
                    title=f"Evaluation Progress ({len(results)}/{total_tasks})"
                )
                new_table.add_column("Model")
                new_table.add_column("Eligible")
                new_table.add_column("Pass Rate")
                new_table.add_column("Avg Latency")

                # Aggregate stats by model
                stats = {}
                for r in results:
                    key = r["model"]
                    s = stats.setdefault(
                        key,
                        {
                            "eligible": 0,
                            "passed": 0,
                            "latency_sum": 0.0,
                            "latency_count": 0,
                        },
                    )
                    test_results = r.get("tests", {})
                    if self._is_overall_eligible(test_results):
                        s["eligible"] += 1
                    if test_results.get("overall_pass", False):
                        s["passed"] += 1
                    latency = r.get("metrics", {}).get("api_latency")
                    if latency is not None:
                        s["latency_sum"] += latency
                        s["latency_count"] += 1

                for model, s in stats.items():
                    pass_rate = (
                        s["passed"] / s["eligible"] * 100 if s["eligible"] else 0
                    )
                    avg_latency = (
                        s["latency_sum"] / s["latency_count"]
                        if s["latency_count"]
                        else None
                    )
                    new_table.add_row(
                        model,
                        str(s["eligible"]),
                        f"{pass_rate:.1f}%",
                        f"{avg_latency:.2f}s" if avg_latency is not None else "N/A",
                    )

                live.update(new_table)

        return results

    def _run_task(
        self,
        task: dict,
        run_path: Path,
        logger: logging.Logger | None = None,
        prompt_override: str | None = None,
    ) -> list[dict]:
        """Run one task: a single loop, or a variation batch when batch_size is set."""
        arguments = {
            "task": task,
            "run_path": run_path,
            "logger": logger,
            "prompt_override": prompt_override,
        }
        if task.get("batch_size"):
            return self._run_batch(**arguments)
        return [self._run_single(**arguments)]

    def _new_result(self, task: dict) -> dict:
        """Build the result record for one loop, before generation."""
        result = {
            "schema_version": SCHEMA_VERSION,
            "case_name": task["case_name"],
            "test_params": task["test_params"],
            "task_id": task.get("task_id"),
            "model": task["model"],
            "provider": task["provider"],
            "prompt": task["full_prompt"],
            "original_prompt": task["original_prompt"],
            "root": task["root"],
            "scale": task["scale"],
            "config": {
                "use_thinking": task["use_thinking"],
                "effort": task["effort"],
                "temperature": self.temperature,
                "variation_name": task["variation_name"],
            },
            "metrics": {
                "api_latency": None,
                "attempt_latency": None,
                "cost": None,
                "cost_available": False,
            },
            "tests": {},
            "error": None,
        }
        if "batch_index" in task:
            result["batch"] = {
                "index": task["batch_index"],
                "size": task["batch_size"],
            }
        return result

    def _log_task_failure(
        self, logger: logging.Logger, task: dict, error: Exception
    ) -> None:
        logger.error(
            "Task failed: task_id=%s provider=%s model=%s root=%s scale=%s variation=%s "
            "error_type=%s\nTraceback:\n%s",
            task.get("task_id"),
            task["provider"],
            task["model"],
            task["root"],
            task["scale"],
            task["variation_name"],
            type(error).__name__,
            # Core reports unsaved batch loops without a traceback.
            self._format_traceback(error)
            or "  Not available. See error in this task's test_results.json.",
        )

    @staticmethod
    def _mark_generation_failed(
        result: dict, error: Exception, attempt_latency: float
    ) -> None:
        result["metrics"]["attempt_latency"] = attempt_latency
        result["error"] = str(error)
        result["tests"]["overall_pass"] = False
        result["tests"]["overall_status"] = (
            "rate_limited"
            if isinstance(error, ProviderRateLimitError)
            else "generation_error"
        )

    def _run_single(
        self,
        task: dict,
        run_path: Path,
        logger: logging.Logger | None = None,
        prompt_override: str | None = None,
    ) -> dict:
        """
        Run single generation, tests, and save results.

        Args:
            task: Task dictionary with all parameters
            run_path: Path to save results
            logger: Run logger for task failures
            prompt_override: Optional system prompt passed to Core

        Returns:
            dict: Result dictionary
        """
        result = self._new_result(task)
        logger = logger or logging.Logger(__name__)

        # Generate MIDI
        start_time = time.perf_counter()
        try:
            adapter = EvalEngineAdapter(
                run_path / "core_artifacts", prompt_override=prompt_override
            )
            midi_file, messages, cost = adapter.generate(
                description=task["original_prompt"],
                key=task["root"],
                scale=task["scale"],
                model=task["model"],
                provider=task["provider"],
                temperature=self.temperature,
                use_thinking=task["use_thinking"],
                effort=task["effort"],
                ollama_num_ctx=task.get("ollama_num_ctx"),
            )
            time_elapsed = time.perf_counter() - start_time

            result["metrics"]["api_latency"] = time_elapsed
            result["metrics"]["attempt_latency"] = time_elapsed
            result["metrics"]["cost"] = cost
            result["metrics"]["cost_available"] = cost is not None
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            unsaved = e if isinstance(e, UnsavedLoopError) else None
            # Log Core's original error so its type and traceback stay visible.
            self._log_task_failure(logger, task, (unsaved and unsaved.__cause__) or e)
            self._mark_generation_failed(result, e, elapsed)
            if unsaved:
                result["metrics"]["cost"] = unsaved.cost
                result["metrics"]["cost_available"] = unsaved.cost is not None
            # Still save the result even on failure
            messages = unsaved.messages if unsaved else []
            self._save_results(result, None, messages, run_path, task)
            if unsaved:
                self._save_loop_json(unsaved.loop, run_path, task)
            return result

        # Run tests
        result["tests"] = self.run_tests(
            midi_data=midi_file,
            root=task["root"],
            scale=task["scale"],
            test_params=task["test_params"],
        )
        # Save results
        self._save_results(result, midi_file, messages, run_path, task)

        return result

    def _run_batch(
        self,
        task: dict,
        run_path: Path,
        logger: logging.Logger | None = None,
        prompt_override: str | None = None,
    ) -> list[dict]:
        """Generate one variation batch and score each loop as its own result.

        Each loop is saved under ``results/<task_id>-b<n>`` with its JSON in
        ``loop.json``. A loop Core could not save records a failed result without
        affecting the others. A batch that raises records ``batch_size`` failed
        results, so every batch counts the same number of loops.
        Every loop records an equal share of the batch's ``attempt_latency`` and
        cost, so run totals count each batch once. Saved loops also record the
        whole batch's ``api_latency``; failed ones leave it None.
        """
        size = task["batch_size"]
        items = [
            {**task, "task_id": f"{task['task_id']}-b{index + 1}", "batch_index": index}
            for index in range(size)
        ]
        results = [self._new_result(item) for item in items]
        logger = logger or logging.Logger(__name__)

        start_time = time.perf_counter()
        try:
            adapter = EvalEngineAdapter(
                run_path / "core_artifacts", prompt_override=prompt_override
            )
            loops, messages, cost = adapter.generate_variations(
                description=task["original_prompt"],
                key=task["root"],
                scale=task["scale"],
                model=task["model"],
                provider=task["provider"],
                count=size,
                temperature=self.temperature,
                use_thinking=task["use_thinking"],
                effort=task["effort"],
                ollama_num_ctx=task.get("ollama_num_ctx"),
            )
        except Exception as e:
            self._log_task_failure(logger, task, e)
            elapsed = time.perf_counter() - start_time
            # A failed batch from Core still ran, and may have been billed.
            failed = isinstance(e, VariationBatchError)
            messages = e.messages if failed else []
            share = e.cost / size if failed and e.cost is not None else None
            for item, result in zip(items, results, strict=True):
                self._mark_generation_failed(result, e, elapsed / size)
                result["metrics"]["cost"] = share
                result["metrics"]["cost_available"] = share is not None
                self._save_results(result, None, messages, run_path, item)
            return results

        elapsed = time.perf_counter() - start_time
        share = cost / size if cost is not None else None
        for item, result, (midi_file, loop) in zip(items, results, loops, strict=True):
            result["metrics"]["cost"] = share
            result["metrics"]["cost_available"] = share is not None
            if isinstance(midi_file, UnsavedLoopError):
                self._log_task_failure(logger, item, midi_file)
                self._mark_generation_failed(result, midi_file, elapsed / size)
                self._save_results(result, None, messages, run_path, item)
                self._save_loop_json(loop, run_path, item)
                continue
            result["metrics"]["api_latency"] = elapsed
            result["metrics"]["attempt_latency"] = elapsed / size
            result["tests"] = self.run_tests(
                midi_data=midi_file,
                root=task["root"],
                scale=task["scale"],
                test_params=task["test_params"],
            )
            self._save_results(result, midi_file, messages, run_path, item)
            self._save_loop_json(loop, run_path, item)
        return results

    @staticmethod
    def _save_loop_json(loop: Loop, run_path: Path, task: dict) -> None:
        """Save the loop's JSON beside its results."""
        loop_path = run_path / "results" / task["task_id"] / "loop.json"
        loop_path.write_text(loop.model_dump_json(indent=2), encoding="utf-8")

    def _save_results(
        self,
        result: dict,
        midi_data: MidiFile,
        messages: list,
        run_path: Path,
        task: dict,
    ) -> None:
        """
        Save MIDI, messages, and test results to disk.

        Args:
            result: Result dictionary
            midi_data: MIDI file object (or None on failure)
            messages: Chat messages list
            run_path: Base path for this run
            task: Task dictionary with path info
        """
        task_id = task["task_id"]
        result_dir = run_path / "results" / task_id
        result_dir.mkdir(parents=True, exist_ok=False)

        # Save MIDI
        if midi_data is not None:
            midi_path = result_dir / "loop.mid"
            midi_data.save(str(midi_path))

        # Save messages (for fine-tuning)
        messages_path = result_dir / "messages.json"
        with messages_path.open("w", encoding="utf-8") as f:
            json.dump(messages, f, indent=2)

        # Save test results
        results_path = result_dir / "test_results.json"
        with results_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    def _generate_summary(self, all_results: list[dict], config: dict) -> dict:
        """
        Aggregate results into summary statistics.

        Args:
            all_results: List of all result dictionaries
            config: Original configuration dictionary

        Returns:
            dict: Summary with aggregated statistics
        """
        summary = {
            "run_id": config["run_id"],
            "config": config,
            "totals": {
                "total_generations": len(all_results),
                "successful_generations": 0,
                "failed_generations": 0,
                "generation_error_generations": 0,
                "rate_limited_generations": 0,
                "check_error_generations": 0,
                "validation_failed_generations": 0,
                "ineligible_generations": 0,
                "eligible_generations": 0,
                "overall_pass_count": 0,
                "overall_pass_rate": 0.0,
                "total_cost": 0.0,
                "known_cost_generations": 0,
                "unknown_cost_generations": 0,
                "total_time": 0.0,
                "successful_latency_total": 0.0,
                "successful_latency_count": 0,
                "avg_successful_latency": None,
            },
            "by_model": {},
            "by_root": {},
            "by_scale": {},
        }

        for r in all_results:
            outcome = get_overall_status(r)

            # Totals
            if r.get("error"):
                summary["totals"]["failed_generations"] += 1
                if outcome == "rate_limited":
                    summary["totals"]["rate_limited_generations"] += 1
                else:
                    summary["totals"]["generation_error_generations"] += 1
            else:
                summary["totals"]["successful_generations"] += 1

            if outcome in {"passed", "failed"}:
                summary["totals"]["eligible_generations"] += 1
            if outcome == "failed":
                summary["totals"]["validation_failed_generations"] += 1
            elif outcome == "ineligible":
                summary["totals"]["ineligible_generations"] += 1
            elif outcome == "check_error":
                summary["totals"]["check_error_generations"] += 1

            if outcome == "passed":
                summary["totals"]["overall_pass_count"] += 1

            metrics = r.get("metrics", {})
            cost = metrics.get("cost")
            if cost is None:
                summary["totals"]["unknown_cost_generations"] += 1
            else:
                summary["totals"]["total_cost"] += cost
                summary["totals"]["known_cost_generations"] += 1

            attempt_latency = metrics.get("attempt_latency", metrics.get("api_latency"))
            if attempt_latency is not None:
                summary["totals"]["total_time"] += attempt_latency
            successful_latency = metrics.get("api_latency")
            if successful_latency is not None:
                summary["totals"]["successful_latency_total"] += successful_latency
                summary["totals"]["successful_latency_count"] += 1

            # By model
            model = r["model"]
            if model not in summary["by_model"]:
                summary["by_model"][model] = {
                    "provider": r["provider"],
                    "tested": 0,
                    "passed": 0,
                    "failed": 0,
                    "generation_errors": 0,
                    "rate_limited": 0,
                    "check_errors": 0,
                    "validation_failed": 0,
                    "ineligible": 0,
                    "eligible": 0,
                    "pass_rate": 0.0,
                    "total_cost": 0.0,
                    "known_cost_generations": 0,
                    "unknown_cost_generations": 0,
                    "total_latency": 0.0,
                    "successful_latency_count": 0,
                    "avg_latency": None,
                }
            m = summary["by_model"][model]
            m["tested"] += 1
            if outcome == "passed":
                m["passed"] += 1
            if r.get("error"):
                m["failed"] += 1
                if outcome == "rate_limited":
                    m["rate_limited"] += 1
                else:
                    m["generation_errors"] += 1
            elif outcome == "failed":
                m["validation_failed"] += 1
            elif outcome == "ineligible":
                m["ineligible"] += 1
            elif outcome == "check_error":
                m["check_errors"] += 1
            if outcome in {"passed", "failed"}:
                m["eligible"] += 1
            if cost is None:
                m["unknown_cost_generations"] += 1
            else:
                m["total_cost"] += cost
                m["known_cost_generations"] += 1
            if successful_latency is not None:
                m["total_latency"] += successful_latency
                m["successful_latency_count"] += 1

            # By root
            root = r["root"]
            if root not in summary["by_root"]:
                summary["by_root"][root] = {
                    "tested": 0,
                    "passed": 0,
                    "validation_failed": 0,
                    "generation_errors": 0,
                    "rate_limited": 0,
                    "check_errors": 0,
                    "ineligible": 0,
                    "eligible": 0,
                    "pass_rate": 0.0,
                }
            summary["by_root"][root]["tested"] += 1
            if outcome == "passed":
                summary["by_root"][root]["passed"] += 1
            elif outcome == "failed":
                summary["by_root"][root]["validation_failed"] += 1
            elif outcome == "generation_error":
                summary["by_root"][root]["generation_errors"] += 1
            elif outcome == "rate_limited":
                summary["by_root"][root]["rate_limited"] += 1
            elif outcome == "ineligible":
                summary["by_root"][root]["ineligible"] += 1
            elif outcome == "check_error":
                summary["by_root"][root]["check_errors"] += 1
            if outcome in {"passed", "failed"}:
                summary["by_root"][root]["eligible"] += 1

            # By scale
            scale = r["scale"]
            if scale not in summary["by_scale"]:
                summary["by_scale"][scale] = {
                    "tested": 0,
                    "passed": 0,
                    "validation_failed": 0,
                    "generation_errors": 0,
                    "rate_limited": 0,
                    "check_errors": 0,
                    "ineligible": 0,
                    "eligible": 0,
                    "pass_rate": 0.0,
                }
            summary["by_scale"][scale]["tested"] += 1
            if outcome == "passed":
                summary["by_scale"][scale]["passed"] += 1
            elif outcome == "failed":
                summary["by_scale"][scale]["validation_failed"] += 1
            elif outcome == "generation_error":
                summary["by_scale"][scale]["generation_errors"] += 1
            elif outcome == "rate_limited":
                summary["by_scale"][scale]["rate_limited"] += 1
            elif outcome == "ineligible":
                summary["by_scale"][scale]["ineligible"] += 1
            elif outcome == "check_error":
                summary["by_scale"][scale]["check_errors"] += 1
            if outcome in {"passed", "failed"}:
                summary["by_scale"][scale]["eligible"] += 1

        # Calculate rates
        eligible_total = summary["totals"]["eligible_generations"]
        if eligible_total > 0:
            summary["totals"]["overall_pass_rate"] = (
                summary["totals"]["overall_pass_count"] / eligible_total
            )

        for m in summary["by_model"].values():
            if m["eligible"] > 0:
                m["pass_rate"] = m["passed"] / m["eligible"]
            if m["successful_latency_count"]:
                m["avg_latency"] = m["total_latency"] / m["successful_latency_count"]

        if summary["totals"]["successful_latency_count"]:
            summary["totals"]["avg_successful_latency"] = (
                summary["totals"]["successful_latency_total"]
                / summary["totals"]["successful_latency_count"]
            )

        for r in summary["by_root"].values():
            if r["eligible"] > 0:
                r["pass_rate"] = r["passed"] / r["eligible"]

        for s in summary["by_scale"].values():
            if s["eligible"] > 0:
                s["pass_rate"] = s["passed"] / s["eligible"]

        return summary

    def _sanitize_filename(self, text: str, max_len: int = 50) -> str:
        """
        Create safe filename from text.

        Args:
            text: Original text
            max_len: Maximum length of output

        Returns:
            str: Sanitized filename
        """
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        suffix = f"-{digest}"
        if max_len <= len(suffix):
            raise ValueError("max_len must leave room for a readable path component")

        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in text)
        safe = safe.strip("._-") or "item"
        readable_length = max_len - len(suffix)
        safe = safe[:readable_length].rstrip("._-") or "item"
        return f"{safe}{suffix}"

    def _create_run_directory(self, run_name: str) -> tuple[Path, str, str]:
        """Create a collision-resistant directory and return its authoritative metadata."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run_id = f"{timestamp}_{self._sanitize_filename(run_name, max_len=32)}_{uuid4().hex[:16]}"
        run_path = self.output_dir / run_id
        run_path.mkdir(parents=True, exist_ok=False)
        return run_path, run_id, timestamp

    @staticmethod
    def _task_fingerprint(task: dict) -> str:
        """Return a stable digest of the per-task inputs.

        Run-wide settings, such as temperature, are recorded in config.json.
        """
        task_inputs = {
            key: task.get(key)
            for key in (
                "provider",
                "model",
                "case_name",
                "original_prompt",
                "full_prompt",
                "root",
                "scale",
                "variation_name",
                "use_thinking",
                "effort",
                "test_params",
            )
        }
        canonical = json.dumps(
            task_inputs, sort_keys=True, separators=(",", ":"), default=str
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main() -> None:
    """Run the guarded broad cloud-evaluation example."""

    if not confirm_direct_evaluation():
        raise SystemExit(1)

    evaluator = Evaluator(output_dir="runs", temperature=0.0)
    evaluator.evaluate(
        cases=[
            EvaluationCase(
                name=f"{duration} arp",
                prompt=f"An arpeggiator in only {duration} notes",
                test_params={"duration": {"duration": duration}},
            )
            for duration in ("quarter", "eighth", "sixteenth")
        ],
        roots=["C", "A", "F#", "Eb"],
        models=[
            "gpt-5.5",
            "gpt-5.4",
            "gpt-5.4-mini",
            "gemini-3.8-flash",
            "gemini-4-carbon",
            "gemini-3.1-flash-lite",
            "claude-sonnet-4-6",
            "claude-opus-4-6",
            "claude-opus-4-5",
        ],
        run_name="top cloud models",
        test_reasoning=True,
    )


if __name__ == "__main__":
    main()
