import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import PathDistribution
from types import SimpleNamespace

import conductor_core
import pytest
from conductor_core import GenerationRequest, VariationGenerationRequest
from conductor_core.errors import ProviderRateLimitError
from conductor_core.models import Loop
from conductor_core.music import get_model_info
from conductor_core.storage import FilesystemArtifactStore
from conductor_core.variations import (
    VariationBatchMetadata,
    VariationBatchResult,
    VariationDiagnostic,
)
from mido import Message, MidiFile

import conductor_eval.evaluator as evaluator_module
from conductor_eval import EvalEngineAdapter, EvaluationCase, Evaluator
from conductor_eval.outcomes import get_overall_status

GIT_DIRECT_URL = json.dumps(
    {
        "url": "https://example.com/conductor-core.git",
        "vcs_info": {"vcs": "git", "commit_id": "a" * 40},
    }
)


def test_texture_checks_are_available():
    assert {"monophony", "polyphony"} <= Evaluator.AVAILABLE_TESTS.keys()


def test_harmonic_checks_are_available():
    assert {
        "chord_progression",
        "harmonic_rhythm",
        "chord_event_positions",
    } <= Evaluator.AVAILABLE_TESTS.keys()


def test_ollama_discovery_returns_models(monkeypatch):
    monkeypatch.setattr(
        "conductor_eval.evaluator.ollama_api.get_model_list",
        lambda: ["llama3.2", "qwen3"],
    )

    assert Evaluator._discover_ollama_models() == ["llama3.2", "qwen3"]


def test_unknown_names_in_a_model_list_stop_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "conductor_eval.evaluator.ollama_api.get_model_list", lambda: ["local:1b"]
    )

    def fail_generation(*args, **kwargs):
        pytest.fail("a run with unknown models must not generate")

    monkeypatch.setattr(EvalEngineAdapter, "generate", fail_generation)
    known = next(iter(get_model_info()["models"]["OpenAI"]))

    with pytest.raises(ValueError, match="'typo-1', 'typo-2'") as exc_info:
        Evaluator(output_dir=tmp_path).evaluate(
            cases=[EvaluationCase("Warm", "warm loop", {})],
            roots=["C"],
            models=[known, "typo-1", "local:1b", "typo-2"],
            run_name="unknown",
        )

    assert known not in str(exc_info.value)
    assert "'local:1b'" not in str(exc_info.value)


def test_cloud_models_resolve_by_group_or_exact_catalog_name(monkeypatch):
    monkeypatch.setattr(
        Evaluator, "_discover_ollama_models", staticmethod(lambda: ["local:1b"])
    )
    catalog = get_model_info()["models"]
    evaluator = Evaluator()

    def resolve(models):
        return evaluator._resolve_models(models, logging.getLogger())

    # A provider that Core adds must be added to Eval too.
    assert sorted(resolve("all")) == sorted(
        [(provider, model) for provider in catalog for model in catalog[provider]]
        + [("Ollama", "local:1b")]
    )
    assert resolve("openrouter") == [
        ("OpenRouter", model) for model in catalog["OpenRouter"]
    ]

    name = next(iter(catalog["OpenRouter"]))
    assert resolve([name, "local:1b"]) == [("OpenRouter", name), ("Ollama", "local:1b")]
    with pytest.raises(ValueError, match="full catalog name"):
        resolve([name.split("/")[1]])


def test_direct_run_names_only_models_core_knows(monkeypatch):
    monkeypatch.setattr(evaluator_module, "confirm_direct_evaluation", lambda: True)
    monkeypatch.setattr(Evaluator, "_discover_ollama_models", staticmethod(list))
    requested = {}
    monkeypatch.setattr(Evaluator, "evaluate", lambda self, **kw: requested.update(kw))

    evaluator_module.main()

    resolved = Evaluator()._resolve_models(requested["models"], logging.getLogger())
    assert [model for _, model in resolved] == requested["models"]


def test_ollama_discovery_returns_empty_when_unavailable(monkeypatch):
    def fail_discovery():
        raise RuntimeError("Ollama is unavailable")

    monkeypatch.setattr(
        "conductor_eval.evaluator.ollama_api.get_model_list", fail_discovery
    )

    assert Evaluator._discover_ollama_models() == []


def test_evaluator_initialization_preserves_root_logging(tmp_path):
    root_logger = logging.getLogger()
    original_level = root_logger.level
    original_handlers = tuple(root_logger.handlers)
    sentinel = logging.NullHandler()
    root_logger.addHandler(sentinel)

    try:
        output_dir = tmp_path / "evaluations"
        Evaluator(output_dir=output_dir)

        assert root_logger.level == original_level
        assert tuple(root_logger.handlers) == (*original_handlers, sentinel)
        assert not output_dir.exists()
    finally:
        root_logger.removeHandler(sentinel)


def test_successful_evaluation_log_is_minimal(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    evaluator.evaluate(
        cases=[EvaluationCase("Warm", "warm loop", {})],
        roots=["C"],
        models=[],
        run_name="minimal",
    )

    run_path = next((tmp_path / "evaluations").iterdir())
    log_contents = (run_path / "run.log").read_text(encoding="utf-8")

    assert "Starting evaluation 'minimal' with 0 total tasks" in log_contents
    assert "Evaluation complete. Results saved to" in log_contents
    assert "Generation completed" not in log_contents
    assert "Checks completed" not in log_contents
    assert "Saved result artifacts" not in log_contents


def test_evaluations_keep_logs_and_artifacts_isolated_when_overlapping(
    monkeypatch, tmp_path
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    resolution_barrier = threading.Barrier(2)
    task_barrier = threading.Barrier(2)
    errors = []
    run_uuids = iter(["a" * 32, "b" * 32])

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 7, 26, 12, 34, 56, 789012, tzinfo=tz)

    def resolve_models(models, logger):
        resolution_barrier.wait(timeout=5)
        marker = threading.current_thread().name
        logger.info("Resolving models for %s", marker)
        return [("Ollama", marker)]

    def generate_tasks(**kwargs):
        marker = kwargs["resolved_models"][0][1]
        return [{"provider": "Ollama", "model": marker, "marker": marker}]

    def run_single(task, run_path, logger, prompt_override=None):
        task_barrier.wait(timeout=5)
        logger.info("Running task marker=%s", task["marker"])
        return {
            "provider": task["provider"],
            "model": task["model"],
            "root": "C",
            "scale": "major",
            "metrics": {
                "api_latency": 1.0,
                "attempt_latency": 1.0,
                "cost": 0.0,
            },
            "tests": {"overall_pass": True, "overall_status": "passed"},
            "error": None,
        }

    monkeypatch.setattr("conductor_eval.evaluator.datetime", FixedDatetime)
    monkeypatch.setattr(
        "conductor_eval.evaluator.uuid4",
        lambda: SimpleNamespace(hex=next(run_uuids)),
    )
    monkeypatch.setattr(evaluator, "_resolve_models", resolve_models)
    monkeypatch.setattr(evaluator, "_generate_tasks", generate_tasks)
    monkeypatch.setattr(evaluator, "_run_single", run_single)

    def run_evaluation():
        try:
            evaluator.evaluate(
                cases=[EvaluationCase("Warm", "warm loop", {})],
                roots=["C"],
                models="none",
                run_name="same-name",
            )
        except Exception as error:
            errors.append(error)

    threads = [
        threading.Thread(
            target=run_evaluation,
            name=f"evaluation-{index}",
        )
        for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not errors

    run_paths = list((tmp_path / "evaluations").iterdir())
    assert len(run_paths) == 2
    assert len({path.name for path in run_paths}) == 2
    assert all(
        path.name.startswith("20260726_123456_789012_same-name-") for path in run_paths
    )

    for run_path in run_paths:
        log_contents = (run_path / "run.log").read_text(encoding="utf-8")
        config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
        other_paths = [path for path in run_paths if path != run_path]
        marker = config["models"][0][1]
        other_marker = next(
            json.loads((path / "config.json").read_text(encoding="utf-8"))["models"][0][
                1
            ]
            for path in other_paths
        )
        assert config["run_id"] == run_path.name
        assert summary["run_id"] == run_path.name
        assert "Starting evaluation 'same-name'" in log_contents
        assert f"Running task marker={marker}" in log_contents
        assert f"Running task marker={other_marker}" not in log_contents
        assert str(run_path) in log_contents
        assert all(str(other_path) not in log_contents for other_path in other_paths)


@pytest.mark.parametrize(
    ("direct_url", "imported_from", "expected_commit"),
    [
        pytest.param(GIT_DIRECT_URL, ".", "a" * 40, id="git"),
        pytest.param(GIT_DIRECT_URL, "copy", None, id="imported-from-a-copy"),
        pytest.param(
            json.dumps(
                {"url": "file:///conductor-core", "dir_info": {"editable": True}}
            ),
            "source",
            None,
            id="editable",
        ),
        pytest.param(None, ".", None, id="no-direct-url"),
        pytest.param("not json", ".", None, id="unreadable"),
    ],
)
def test_run_records_installed_core_version_and_commit(
    monkeypatch, tmp_path, direct_url, imported_from, expected_commit
):
    dist_info = tmp_path / "conductor_core-9.8.7.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: conductor-core\nVersion: 9.8.7\n",
        encoding="utf-8",
    )
    if direct_url is not None:
        (dist_info / "direct_url.json").write_text(direct_url, encoding="utf-8")
    monkeypatch.setattr(
        evaluator_module, "distribution", lambda name: PathDistribution(dist_info)
    )
    monkeypatch.setattr(
        conductor_core,
        "__file__",
        str(tmp_path / imported_from / "conductor_core" / "__init__.py"),
    )
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    monkeypatch.setattr(evaluator, "_resolve_models", lambda models, logger: [])

    run_id = evaluator.evaluate(
        cases=[EvaluationCase("Warm", "warm loop", {})],
        roots=["C"],
        models="none",
        run_name="core-build",
    )["run_id"]

    run_path = tmp_path / "evaluations" / run_id
    config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
    for saved in (config, summary["config"]):
        assert saved["core_version"] == "9.8.7"
        assert saved["core_commit"] == expected_commit


class _MissingVersionRaises(PathDistribution):
    """Mimic Python's planned KeyError for a missing Version field."""

    @property
    def version(self):
        raise KeyError("Version")


@pytest.mark.parametrize("distribution_type", [PathDistribution, _MissingVersionRaises])
def test_unreadable_core_version_stops_before_creating_a_run(
    monkeypatch, tmp_path, distribution_type
):
    dist_info = tmp_path / "conductor_core-9.8.7.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: conductor-core\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        evaluator_module, "distribution", lambda name: distribution_type(dist_info)
    )
    output_dir = tmp_path / "evaluations"

    with pytest.raises(RuntimeError, match="conductor-core version"):
        Evaluator(output_dir=output_dir).evaluate(
            cases=[EvaluationCase("Warm", "warm loop", {})],
            roots=["C"],
            models="none",
            run_name="core-build",
        )

    assert not list(output_dir.glob("*"))


def test_failed_evaluation_retains_and_closes_its_run_log(monkeypatch, tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    created_logger = None
    created_handler = None
    create_run_logger = evaluator._create_run_logger

    def fail_resolution(models, logger):
        raise RuntimeError("model resolution failed")

    def track_run_logger(run_path, run_id):
        nonlocal created_logger, created_handler
        created_logger, created_handler = create_run_logger(run_path, run_id)
        return created_logger, created_handler

    monkeypatch.setattr(evaluator, "_resolve_models", fail_resolution)
    monkeypatch.setattr(evaluator, "_create_run_logger", track_run_logger)

    with pytest.raises(RuntimeError, match="model resolution failed"):
        evaluator.evaluate(
            cases=[EvaluationCase("Warm", "warm loop", {})],
            roots=["C"],
            models="none",
            run_name="failure",
        )

    run_path = next((tmp_path / "evaluations").iterdir())
    log_contents = (run_path / "run.log").read_text(encoding="utf-8")

    assert "Evaluation failed: run_path=" in log_contents
    assert "error_type=RuntimeError" in log_contents
    assert "Traceback:" in log_contents
    assert "model resolution failed" not in log_contents
    assert created_logger is not None
    assert created_handler is not None
    assert created_logger.name not in logging.Logger.manager.loggerDict
    assert not created_logger.handlers
    assert created_handler.stream is None


# Cloud and Ollama tasks reach _run_single through different batch runners.
@pytest.mark.parametrize("provider", ["Ollama", "OpenAI", "OpenRouter"])
def test_prompt_override_reaches_core_and_is_recorded(monkeypatch, tmp_path, provider):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    override = "You write tiny loops."
    system_prompts = []
    providers = []
    # Core rejects cloud model IDs missing from its catalog before routing.
    model = (
        "local"
        if provider == "Ollama"
        else next(iter(get_model_info()["models"][provider]))
    )

    def fake_generate_midi(**kwargs):
        system_prompts.append(kwargs["system_prompt"])
        providers.append(kwargs["provider"])
        raise RuntimeError("stop before any provider call")

    monkeypatch.setattr(
        "conductor_core.engine.routing.generate_midi", fake_generate_midi
    )
    monkeypatch.setattr(
        evaluator, "_resolve_models", lambda models, logger: [(provider, model)]
    )

    evaluator.evaluate(
        cases=[EvaluationCase("Warm", "warm loop", {})],
        roots=["C"],
        models="local",
        run_name="override",
        prompt_override=override,
    )

    assert system_prompts == [override, override]  # C major and C minor
    assert providers == [provider, provider]
    run_path = next((tmp_path / "evaluations").iterdir())
    config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    assert config["prompt_override_used"] is True
    assert (
        config["prompt_override_sha256"]
        == (hashlib.sha256(override.encode("utf-8")).hexdigest()[:12])
    )
    assert (run_path / "prompt_override.txt").read_bytes() == override.encode("utf-8")


@pytest.mark.parametrize("batch_size", [None, 2])
def test_ollama_num_ctx_reaches_core_and_is_recorded(monkeypatch, tmp_path, batch_size):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    contexts = []

    def fake_provider_call(**kwargs):
        contexts.append(kwargs["ollama_num_ctx"])
        raise RuntimeError("stop before any provider call")

    monkeypatch.setattr(
        "conductor_core.engine.routing.generate_midi", fake_provider_call
    )
    monkeypatch.setattr(
        "conductor_core.engine.routing.generate_variations", fake_provider_call
    )
    monkeypatch.setattr(
        evaluator, "_resolve_models", lambda models, logger: [("Ollama", "local")]
    )

    summary = evaluator.evaluate(
        cases=[EvaluationCase("Warm", "warm loop", {}, scales=["major"])],
        roots=["C"],
        models="local",
        run_name="context",
        batch_size=batch_size,
        ollama_num_ctx=16384,
    )

    assert contexts == [16384]
    config = json.loads(
        (tmp_path / "evaluations" / summary["run_id"] / "config.json").read_text(
            encoding="utf-8"
        )
    )
    assert config["ollama_num_ctx"] == 16384


@pytest.mark.parametrize(
    ("ollama_num_ctx", "error"),
    [(0, ValueError), (-4096, ValueError), (True, TypeError), ("16384", TypeError)],
)
def test_invalid_ollama_num_ctx_is_rejected_before_the_run(
    tmp_path, ollama_num_ctx, error
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    with pytest.raises(error, match="ollama_num_ctx"):
        evaluator.evaluate(
            cases=[EvaluationCase("Warm", "warm loop", {})],
            roots=["C"],
            models="local",
            run_name="context",
            ollama_num_ctx=ollama_num_ctx,
        )
    assert not (tmp_path / "evaluations").exists()


class RecordingEngine:
    def __init__(self, result):
        self.result = result
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return self.result

    def generate_variations(self, request):
        self.requests.append(request)
        return self.result


def test_eval_engine_adapter_delegates_generation_to_core(tmp_path):
    midi_path = tmp_path / "core-loop.mid"
    MidiFile().save(midi_path)
    core_result = SimpleNamespace(
        midi_path=str(midi_path),
        messages=[{"role": "assistant", "content": "loop"}],
        cost=0.125,
    )
    engine = RecordingEngine(core_result)
    adapter = EvalEngineAdapter(tmp_path / "core-artifacts", engine=engine)

    midi, messages, cost = adapter.generate(
        description="warm quarter-note arpeggio",
        key="C",
        scale="major",
        model="local-test",
        provider="Ollama",
        temperature=0.2,
        use_thinking=True,
        effort="medium",
    )

    assert isinstance(midi, MidiFile)
    assert midi_path.exists()
    assert messages == core_result.messages
    assert cost == core_result.cost
    assert engine.requests == [
        GenerationRequest(
            key="C",
            scale="major",
            description="warm quarter-note arpeggio",
            model="local-test",
            provider="Ollama",
            temperature=0.2,
            use_thinking=True,
            effort="medium",
            render_audio=False,
        )
    ]


def test_save_results_uses_unique_safe_task_directory(tmp_path):
    evaluator = Evaluator(output_dir=str(tmp_path / "evaluations"))
    run_path = tmp_path / "run"
    midi = MidiFile()
    messages = [{"role": "user", "content": "prompt"}]
    result = {
        "model": "gpt-test",
        "provider": "OpenAI",
        "tests": {"overall_pass": True, "overall_status": "passed"},
    }
    task = {
        "provider": "OpenAI",
        "model": "gpt-test",
        "original_prompt": "warm loop",
        "root": "C",
        "scale": "major",
        "variation_name": "standard",
        "task_id": "task-warm_loop-0123456789abcdef-1",
    }

    evaluator._save_results(result, midi, messages, run_path, task)

    result_dir = run_path / "results" / task["task_id"]
    assert (result_dir / "loop.mid").exists()
    legacy_filename = "output" + ".mid"
    assert not (result_dir / legacy_filename).exists()
    assert (
        json.loads((result_dir / "messages.json").read_text(encoding="utf-8"))
        == messages
    )


def test_create_run_directory_returns_compact_authoritative_metadata(
    tmp_path, monkeypatch
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    frozen_time = datetime(2026, 7, 28, 12, 34, 56, 789012, tzinfo=timezone.utc)
    monkeypatch.setattr(
        evaluator_module, "datetime", SimpleNamespace(now=lambda _tz: frozen_time)
    )
    monkeypatch.setattr(
        evaluator_module,
        "uuid4",
        lambda: SimpleNamespace(hex="0123456789abcdef" * 2),
    )

    run_path, run_id, timestamp = evaluator._create_run_directory("same name")

    assert timestamp == "20260728_123456_789012"
    assert run_id == "20260728_123456_789012_same_name-f03c3f373761_0123456789abcdef"
    assert run_path.name == run_id
    assert run_path.is_dir()


def test_create_run_directory_fails_for_exact_collision(tmp_path, monkeypatch):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    monkeypatch.setattr(
        evaluator_module,
        "datetime",
        SimpleNamespace(
            now=lambda _tz: datetime(
                2026, 7, 28, 12, 34, 56, 789012, tzinfo=timezone.utc
            )
        ),
    )
    monkeypatch.setattr(
        evaluator_module,
        "uuid4",
        lambda: SimpleNamespace(hex="0123456789abcdef" * 2),
    )

    evaluator._create_run_directory("same name")

    with pytest.raises(FileExistsError):
        evaluator._create_run_directory("same name")


def test_generate_tasks_uses_distinct_ids_for_normalization_collisions(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    tasks = evaluator._generate_tasks(
        cases=[EvaluationCase(name, name, {}) for name in ("warm/loop", "warm_loop")],
        roots=["C"],
        resolved_models=[("OpenAI", "gpt-test")],
        test_reasoning=False,
    )

    assert len({task["task_id"] for task in tasks}) == len(tasks)
    assert all(task["task_id"].startswith("task-warm_loop-") for task in tasks)
    assert all(len(task["task_id"].split("-")[-2]) == 16 for task in tasks)


def test_task_identity_includes_case_name_and_expectations(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path)

    def task_id(name, voices):
        case = EvaluationCase(name, "chords", {"polyphony": {"min_voices": voices}})
        return evaluator._generate_tasks([case], ["C"], [("Ollama", "local")], False)[
            0
        ]["task_id"]

    baseline = task_id("Warm/Loop", 3)
    assert baseline == task_id("Warm/Loop", 3)
    assert baseline != task_id("Warm_Loop", 3)
    assert baseline != task_id("Warm/Loop", 4)


def test_generate_tasks_qualifies_repeated_identical_tasks_with_occurrences(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    tasks = evaluator._generate_tasks(
        cases=[EvaluationCase("Same", "same prompt", {})],
        roots=["C"] * 3,
        resolved_models=[("OpenAI", "gpt-test")],
        test_reasoning=False,
    )

    major_ids = [task["task_id"] for task in tasks if task["scale"] == "major"]
    assert [task_id.rsplit("-", 1)[-1] for task_id in major_ids] == ["1", "2", "3"]


def test_save_results_uses_compact_task_directory_and_fails_on_collision(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    run_path = tmp_path / "run"
    task = {
        "provider": "OpenAI",
        "model": "org/model:v1",
        "original_prompt": "x" * 500,
        "root": "C",
        "scale": "major",
        "variation_name": "standard",
        "task_id": "task-" + ("x" * 18) + "-0123456789abcdef-1",
    }

    evaluator._save_results({"task_id": task["task_id"]}, None, [], run_path, task)

    result_dir = run_path / "results" / task["task_id"]
    assert (result_dir / "test_results.json").exists()
    assert len(str(result_dir.relative_to(run_path))) < 100

    with pytest.raises(FileExistsError):
        evaluator._save_results({"task_id": task["task_id"]}, None, [], run_path, task)


def test_saved_results_use_each_cases_expectations_for_the_same_prompt(
    monkeypatch, tmp_path
):
    def generate(self, **kwargs):
        midi = MidiFile(ticks_per_beat=480)
        track = midi.add_track()
        track.append(Message("note_on", note=60, velocity=80))
        track.append(Message("note_off", note=60, time=480))
        return midi, [], 0.0

    monkeypatch.setattr(EvalEngineAdapter, "generate", generate)
    evaluator = Evaluator(output_dir=tmp_path)
    monkeypatch.setattr(
        evaluator, "_resolve_models", lambda models, logger: [("Ollama", "local")]
    )
    prompt = "use quarter notes"
    params = {"duration": {"duration": "eighth"}}
    summary = evaluator.evaluate(
        cases=[
            EvaluationCase(" Key ", prompt, {}),
            EvaluationCase("Rhythm", prompt, params, scales=["major"]),
        ],
        roots=["C"],
        models="local",
        run_name="expectations",
    )
    run = tmp_path / summary["run_id"]
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert config["schema_version"] == 1
    assert config["cases"] == [
        {
            "name": "Key",
            "prompt": prompt,
            "test_params": {},
            "scales": ["major", "minor"],
        },
        {
            "name": "Rhythm",
            "prompt": prompt,
            "test_params": params,
            "scales": ["major"],
        },
    ]
    saved = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (run / "results").glob("*/test_results.json")
    ]
    assert len(saved) == 3
    assert {
        (r["case_name"], r["scale"], r["tests"]["overall_status"]) for r in saved
    } == {
        ("Key", "major", "passed"),
        ("Key", "minor", "passed"),
        ("Rhythm", "major", "failed"),
    }
    for result in saved:
        assert result["schema_version"] == 1
        if result["case_name"] == "Key":
            assert "duration" not in result["tests"]
        else:
            assert result["test_params"]["duration"] == params["duration"]
            assert result["tests"]["duration"]["params"] == params["duration"]


@pytest.mark.parametrize(("pitch", "expected"), [(60, "ineligible"), (61, "failed")])
def test_ineligible_check_prevents_pass_but_preserves_known_failure(
    monkeypatch, tmp_path, pitch, expected
):
    evaluator = Evaluator(output_dir=tmp_path)
    monkeypatch.setitem(
        evaluator.AVAILABLE_TESTS, "monophony", lambda midi: {"total_notes": 0}
    )
    midi = MidiFile()
    track = midi.add_track()
    track.append(Message("note_on", note=pitch, velocity=80))
    track.append(Message("note_off", note=pitch, time=480))
    results = evaluator.run_tests(midi, "C", "major", {"monophony": {}})
    assert results["monophony"]["status"] == "ineligible"
    assert results["overall_status"] == expected
    assert results["overall_pass"] is False


def test_run_tests_routes_polyphony_params_and_updates_overall_pass(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    midi = MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(Message("note_on", note=60, velocity=80, time=0))
    track.append(Message("note_on", note=67, velocity=80, time=0))
    track.append(Message("note_off", note=60, velocity=0, time=480))
    track.append(Message("note_off", note=67, velocity=0, time=0))

    results = evaluator.run_tests(
        midi_data=midi,
        root="C",
        scale="major",
        test_params={"polyphony": {"min_voices": 3}},
    )

    assert results["polyphony"]["params"] == {"min_voices": 3}
    assert results["polyphony"]["passed"] is False
    assert results["overall_pass"] is False


def test_run_tests_injects_root_and_scale_into_chord_progression(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    midi = MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    for pitch in [60, 64, 67]:
        track.append(Message("note_on", note=pitch, velocity=80, time=0))
    track.append(Message("note_off", note=60, velocity=0, time=480))
    track.append(Message("note_off", note=64, velocity=0, time=0))
    track.append(Message("note_off", note=67, velocity=0, time=0))

    results = evaluator.run_tests(
        midi_data=midi,
        root="C",
        scale="major",
        test_params={
            "chord_progression": {
                "progression": ["I"],
                "beats_per_chord": 1,
            }
        },
    )

    assert results["chord_progression"]["passed"] is True
    assert results["chord_progression"]["params"] == {
        "progression": ["I"],
        "beats_per_chord": 1,
        "root": "C",
        "scale": "major",
    }
    assert results["overall_pass"] is True


def test_run_tests_grades_rolled_chord_with_span_checks(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    midi = MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    # Rolled: each tone enters one sixteenth later, and all release at beat 4.
    track.append(Message("note_on", note=60, velocity=80, time=0))
    track.append(Message("note_on", note=64, velocity=80, time=120))
    track.append(Message("note_on", note=67, velocity=80, time=120))
    track.append(Message("note_off", note=60, velocity=0, time=1680))
    track.append(Message("note_off", note=64, velocity=0, time=0))
    track.append(Message("note_off", note=67, velocity=0, time=0))
    spans = {"beats_per_chord": 4, "chord_count": 1}

    results = evaluator.run_tests(
        midi_data=midi,
        root="C",
        scale="major",
        test_params={"chord_spans": spans, "chord_release": spans, "chord_roll": spans},
    )

    assert results["chord_spans"]["status"] == "passed"
    assert results["chord_release"]["status"] == "passed"
    assert results["chord_roll"]["status"] == "passed"
    assert results["overall_pass"] is True


def test_run_tests_marks_span_checks_ineligible_for_empty_midi(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    spans = {"beats_per_chord": 4, "chord_count": 4}

    results = evaluator.run_tests(
        midi_data=MidiFile(ticks_per_beat=480),
        root="C",
        scale="major",
        test_params={"chord_spans": spans, "chord_release": spans, "chord_roll": spans},
    )

    assert results["chord_spans"]["status"] == "ineligible"
    assert results["chord_release"]["status"] == "ineligible"
    assert results["chord_roll"]["status"] == "ineligible"
    assert results["overall_status"] == "ineligible"


def test_run_tests_uses_explicit_duration(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    midi = MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(Message("note_on", note=60, velocity=80, time=0))
    track.append(Message("note_off", note=60, velocity=0, time=480))

    results = evaluator.run_tests(
        midi_data=midi,
        root="C",
        scale="major",
        test_params={"duration": {"duration": "quarter"}},
    )

    assert results["duration"]["incorrect"] == 0
    assert results["duration"]["params"] == {"duration": "quarter"}


def test_run_tests_marks_empty_midi_ineligible(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    results = evaluator.run_tests(
        midi_data=MidiFile(ticks_per_beat=480),
        root="C",
        scale="major",
        test_params={"duration": {"duration": "quarter"}},
    )

    assert results["scale"]["total"] == 0
    assert results["scale"]["status"] == "ineligible"
    assert results["duration"]["total"] == 0
    assert results["duration"]["status"] == "ineligible"
    assert results["overall_pass"] is False
    assert results["overall_status"] == "ineligible"


def test_run_tests_marks_dangling_note_ineligible(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    midi = MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(Message("note_on", note=60, velocity=80, time=0))

    results = evaluator.run_tests(
        midi_data=midi,
        root="C",
        scale="major",
        test_params={"duration": {"duration": "quarter"}},
    )

    assert results["scale"]["total"] == 0
    assert results["scale"]["status"] == "ineligible"
    assert results["duration"]["total"] == 0
    assert results["duration"]["status"] == "ineligible"
    assert results["overall_pass"] is False
    assert results["overall_status"] == "ineligible"


@pytest.mark.parametrize("texture_test", ["monophony", "polyphony"])
def test_run_tests_requires_completed_notes_for_texture_evidence(
    tmp_path, texture_test
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    results = evaluator.run_tests(
        midi_data=MidiFile(ticks_per_beat=480),
        root="C",
        scale="major",
        test_params={texture_test: {}},
    )

    assert results["scale"]["status"] == "ineligible"
    assert results[texture_test]["total_notes"] == 0
    assert results[texture_test]["eligible"] is False
    assert results[texture_test]["status"] == "ineligible"
    assert results["overall_pass"] is False
    assert results["overall_status"] == "ineligible"


def test_run_tests_always_includes_scale_when_callers_omit_it(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    midi = MidiFile(ticks_per_beat=480)
    track = midi.add_track()
    track.append(Message("note_on", note=60, velocity=80, time=0))
    track.append(Message("note_off", note=60, velocity=0, time=480))

    results = evaluator.run_tests(
        midi_data=midi,
        root="C",
        scale="major",
        test_params={"monophony": {}},
    )

    assert results["scale"]["passed"] is True
    assert results["monophony"]["status"] == "passed"
    assert results["overall_pass"] is True
    assert results["overall_status"] == "passed"


def test_run_tests_classifies_checker_exceptions_as_ineligible_check_errors(
    monkeypatch, tmp_path
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    def fail_scale_check(*args, **kwargs):
        raise RuntimeError("checker failed")

    monkeypatch.setattr(
        evaluator,
        "AVAILABLE_TESTS",
        {**evaluator.AVAILABLE_TESTS, "scale": fail_scale_check},
    )

    results = evaluator.run_tests(
        midi_data=MidiFile(ticks_per_beat=480),
        root="C",
        scale="major",
        test_params={},
    )

    assert results["scale"]["ran"] is False
    assert results["scale"]["eligible"] is False
    assert results["scale"]["status"] == "check_error"
    assert results["scale"]["error"] == "checker failed"
    assert results["overall_pass"] is False
    assert results["overall_status"] == "check_error"


@pytest.mark.parametrize(
    ("test_results", "expected"),
    [
        ({"overall_pass": True, "overall_status": "passed"}, True),
        ({"overall_pass": False, "overall_status": "failed"}, True),
        ({"overall_pass": False, "overall_status": "ineligible"}, False),
        ({"overall_pass": False, "overall_status": "generation_error"}, False),
        ({"overall_pass": False, "overall_status": "rate_limited"}, False),
        ({"overall_pass": False, "overall_status": "check_error"}, False),
    ],
)
def test_overall_eligibility_contract_includes_only_valid_verdicts(
    test_results, expected
):
    assert Evaluator._is_overall_eligible(test_results) is expected


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            {"tests": {"overall_status": "rate_limited"}, "error": "throttled"},
            "rate_limited",
        ),
        ({"tests": {}, "error": "provider failed"}, "generation_error"),
    ],
)
def test_get_overall_status_preserves_status(result, expected):
    assert get_overall_status(result) == expected


def test_overall_pass_alone_cannot_distinguish_failure_from_ineligibility():
    with pytest.raises(KeyError, match="overall_status"):
        get_overall_status({"tests": {"overall_pass": False}})


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "4"])
def test_evaluate_rejects_invalid_cloud_concurrency_before_output(tmp_path, value):
    output_dir = tmp_path / "evaluations"
    evaluator = Evaluator(output_dir=output_dir)

    with pytest.raises(
        ValueError, match="max_cloud_concurrency must be a positive integer"
    ):
        evaluator.evaluate(
            cases=[EvaluationCase("Melody", "melody", {})],
            roots=["C"],
            models=[],
            run_name="invalid-concurrency",
            max_cloud_concurrency=value,
        )

    assert not output_dir.exists()


def test_async_batch_caps_each_provider_independently(monkeypatch, tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    active = {"OpenAI": 0, "Anthropic": 0}
    peaks = {"OpenAI": 0, "Anthropic": 0}
    total_active = 0
    total_peak = 0
    lock = threading.Lock()

    def run_single(task, **kwargs):
        nonlocal total_active, total_peak
        provider = task["provider"]
        with lock:
            active[provider] += 1
            total_active += 1
            peaks[provider] = max(peaks[provider], active[provider])
            total_peak = max(total_peak, total_active)
        time.sleep(0.05)
        with lock:
            active[provider] -= 1
            total_active -= 1
        return {
            "provider": provider,
            "model": task["model"],
            "root": "C",
            "scale": "major",
            "metrics": {},
            "tests": {"overall_pass": True, "overall_status": "passed"},
            "error": None,
        }

    monkeypatch.setattr(evaluator, "_run_single", run_single)
    tasks = [
        {"provider": provider, "model": f"model-{index}"}
        for provider in active
        for index in range(4)
    ]

    results = evaluator_module.asyncio.run(
        evaluator._run_async_batch(
            tasks,
            tmp_path,
            logging.Logger("test"),
            max_cloud_concurrency=2,
        )
    )

    assert len(results) == 8
    assert peaks == {"OpenAI": 2, "Anthropic": 2}
    assert total_peak == 4


def test_summary_separates_all_outcomes_and_excludes_noneligible_results(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    statuses = [
        "passed",
        "failed",
        "ineligible",
        "generation_error",
        "rate_limited",
        "check_error",
    ]
    results = [
        {
            "model": "model",
            "provider": "OpenAI",
            "root": "C",
            "scale": "major",
            "metrics": {},
            "tests": {
                "overall_pass": status == "passed",
                "overall_status": status,
            },
            "error": (
                "provider throttled"
                if status == "rate_limited"
                else "generation failed"
                if status == "generation_error"
                else None
            ),
        }
        for status in statuses
    ]

    summary = evaluator._generate_summary(results, {"run_id": "outcome-test"})

    assert summary["totals"]["eligible_generations"] == 2
    assert summary["totals"]["overall_pass_count"] == 1
    assert summary["totals"]["validation_failed_generations"] == 1
    assert summary["totals"]["ineligible_generations"] == 1
    assert summary["totals"]["generation_error_generations"] == 1
    assert summary["totals"]["rate_limited_generations"] == 1
    assert summary["totals"]["check_error_generations"] == 1
    assert summary["totals"]["overall_pass_rate"] == 0.5
    assert summary["by_model"]["model"]["check_errors"] == 1
    assert summary["by_model"]["model"]["rate_limited"] == 1
    assert summary["by_root"]["C"]["check_errors"] == 1
    assert summary["by_scale"]["major"]["check_errors"] == 1


def test_rate_limit_error_is_persisted_as_distinct_outcome(monkeypatch, tmp_path):
    class RateLimitedAdapter:
        def __init__(self, output_dir, prompt_override=None):
            self.output_dir = output_dir

        def generate(self, **kwargs):
            raise ProviderRateLimitError("OpenAI", "account rate exceeded")

    monkeypatch.setattr(evaluator_module, "EvalEngineAdapter", RateLimitedAdapter)
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    task = {
        "provider": "OpenAI",
        "model": "test-model",
        "full_prompt": "prompt in C major",
        "case_name": "Example",
        "test_params": {},
        "original_prompt": "prompt",
        "root": "C",
        "scale": "major",
        "use_thinking": False,
        "effort": None,
        "variation_name": "standard",
        "task_id": "task-rate-limit-0123456789abcdef-1",
    }
    run_path = tmp_path / "run"
    run_path.mkdir()

    result = evaluator._run_single(task, run_path)

    assert result["tests"]["overall_status"] == "rate_limited"
    assert result["tests"]["overall_pass"] is False


def test_generate_tasks_copies_test_params_to_each_task(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    test_params = {"chord_progression": {"progression": ["I"], "beats_per_chord": 1}}
    case = EvaluationCase("Triad", "block chords", test_params)
    test_params["chord_progression"]["progression"].append("V")

    tasks = evaluator._generate_tasks(
        cases=[case],
        roots=["C"],
        resolved_models=[("Ollama", "test-model")],
        test_reasoning=False,
    )

    assert len(tasks) == 2
    tasks[0]["test_params"]["chord_progression"]["progression"].append("IV")
    assert tasks[1]["test_params"]["chord_progression"]["progression"] == ["I"]
    assert case.test_params["chord_progression"]["progression"] == ["I"]


def test_run_tests_rejects_unknown_checks_before_running_any_check(
    monkeypatch, tmp_path
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    def unexpected_scale_check(*args, **kwargs):
        pytest.fail("scale check should not run")

    monkeypatch.setattr(
        evaluator,
        "AVAILABLE_TESTS",
        {**evaluator.AVAILABLE_TESTS, "scale": unexpected_scale_check},
    )

    with pytest.raises(ValueError, match=r"not_a_check"):
        evaluator.run_tests(
            midi_data=MidiFile(),
            root="C",
            scale="major",
            test_params={"not_a_check": {}},
        )


@pytest.mark.parametrize("invalid", ["unknown", "duplicate", "missing duration"])
def test_evaluate_revalidates_cases_before_model_resolution_or_output(
    monkeypatch, tmp_path, invalid
):
    output_dir = tmp_path / "evaluations"
    evaluator = Evaluator(output_dir=output_dir)
    monkeypatch.setattr(
        evaluator,
        "_resolve_models",
        lambda *args, **kwargs: pytest.fail("model resolution"),
    )
    case = EvaluationCase("Melody", "melody", {})
    cases = [case]
    if invalid == "duplicate":
        cases.append(EvaluationCase(" melody ", "another prompt", {}))
        match = "Duplicate"
    elif invalid == "unknown":
        case.test_params["typo"] = {}
        match = "typo"
    else:
        case.test_params["duration"] = {}
        match = "duration"

    with pytest.raises(ValueError, match=match):
        evaluator.evaluate(
            cases=cases,
            roots=["C"],
            models=[],
            run_name="invalid-check",
        )

    assert not output_dir.exists()


def test_summary_preserves_unknown_costs_and_excludes_failed_latency(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    summary = evaluator._generate_summary(
        [
            {
                "model": "reported",
                "provider": "OpenAI",
                "root": "C",
                "scale": "major",
                "metrics": {"cost": 0.25, "api_latency": 2.0, "attempt_latency": 2.0},
                "tests": {"overall_pass": True, "overall_status": "passed"},
                "error": None,
            },
            {
                "model": "unknown",
                "provider": "Ollama",
                "root": "C",
                "scale": "major",
                "metrics": {"cost": None, "api_latency": None, "attempt_latency": 7.0},
                "tests": {"overall_pass": False},
                "error": "timed out",
            },
        ],
        {
            "run_id": "20260723_000000_metric-contract_abc123",
            "timestamp": "20260723_000000",
            "run_name": "metric-contract",
        },
    )

    assert summary["run_id"] == "20260723_000000_metric-contract_abc123"
    assert summary["totals"]["total_cost"] == 0.25
    assert summary["totals"]["known_cost_generations"] == 1
    assert summary["totals"]["unknown_cost_generations"] == 1
    assert summary["totals"]["total_time"] == 9.0
    assert summary["totals"]["avg_successful_latency"] == 2.0
    assert summary["by_model"]["unknown"]["avg_latency"] is None


def test_summary_reports_latency_and_default_rates_for_ineligible_result(tmp_path):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    summary = evaluator._generate_summary(
        [
            {
                "model": "model",
                "provider": "Ollama",
                "root": "C",
                "scale": "major",
                "metrics": {"api_latency": 2.0},
                "tests": {"overall_pass": False, "overall_status": "ineligible"},
                "error": None,
            }
        ],
        {"run_id": "ineligible-metrics"},
    )

    assert summary["by_model"]["model"]["avg_latency"] == 2.0
    assert summary["by_root"]["C"]["pass_rate"] == 0.0
    assert summary["by_scale"]["major"]["pass_rate"] == 0.0


def test_failed_generation_records_attempt_latency_and_contextual_log(
    monkeypatch, tmp_path
):
    class FailingAdapter:
        def __init__(self, output_dir, prompt_override=None):
            self.output_dir = output_dir

        def generate(self, **kwargs):
            raise RuntimeError("provider timed out")

    monkeypatch.setattr("conductor_eval.evaluator.EvalEngineAdapter", FailingAdapter)
    monkeypatch.setattr(
        "conductor_eval.evaluator.time.perf_counter", lambda: next(clock)
    )
    clock = iter([100.0, 103.5])
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    task = {
        "provider": "OpenAI",
        "model": "test-model",
        "full_prompt": "sensitive prompt",
        "case_name": "Example",
        "test_params": {},
        "original_prompt": "sensitive prompt",
        "root": "C",
        "scale": "major",
        "use_thinking": False,
        "effort": None,
        "variation_name": "standard",
        "task_id": "task-prompt-0123456789abcdef-1",
    }

    run_path = tmp_path / "run"
    run_path.mkdir()
    logger, handler = evaluator._create_run_logger(run_path, "failure")
    try:
        result = evaluator._run_single(task, run_path, logger)
    finally:
        evaluator._close_run_logger(logger, handler)

    assert result["error"] == "provider timed out"
    assert result["metrics"] == {
        "api_latency": None,
        "attempt_latency": 3.5,
        "cost": None,
        "cost_available": False,
    }
    log_contents = (run_path / "run.log").read_text(encoding="utf-8")
    assert "Task failed: task_id=task-prompt-0123456789abcdef-1" in log_contents
    assert (
        "provider=OpenAI model=test-model root=C scale=major variation=standard"
        in log_contents
    )
    assert "error_type=RuntimeError" in log_contents
    assert "Traceback:" in log_contents
    assert "sensitive prompt" not in log_contents


def test_run_log_excludes_task_success_telemetry(monkeypatch, tmp_path):
    class SuccessfulAdapter:
        def __init__(self, output_dir, prompt_override=None):
            self.output_dir = output_dir

        def generate(self, **kwargs):
            return MidiFile(), [{"role": "assistant", "content": "loop"}], 0.125

    monkeypatch.setattr("conductor_eval.evaluator.EvalEngineAdapter", SuccessfulAdapter)
    monkeypatch.setattr(
        "conductor_eval.evaluator.time.perf_counter", lambda: next(clock)
    )
    clock = iter([100.0, 101.25])
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    monkeypatch.setattr(
        evaluator,
        "run_tests",
        lambda **kwargs: {"scale": {"passed": True}, "overall_pass": True},
    )
    task = {
        "provider": "OpenAI",
        "model": "test-model",
        "full_prompt": "prompt",
        "case_name": "Example",
        "test_params": {},
        "original_prompt": "prompt",
        "root": "C",
        "scale": "major",
        "use_thinking": False,
        "effort": None,
        "variation_name": "standard",
        "task_id": "task-prompt-0123456789abcdef-1",
    }
    run_path = tmp_path / "run"
    run_path.mkdir()
    logger, handler = evaluator._create_run_logger(run_path, "lifecycle")

    try:
        result = evaluator._run_single(task, run_path, logger)
    finally:
        evaluator._close_run_logger(logger, handler)

    log_contents = (run_path / "run.log").read_text(encoding="utf-8")
    assert result["metrics"]["api_latency"] == 1.25
    assert log_contents == ""


def test_eval_engine_adapter_returns_each_loop_of_a_variation_batch(tmp_path):
    items = []
    for index in range(2):
        midi_path = tmp_path / f"variation-{index}.mid"
        MidiFile().save(midi_path)
        items.append(
            SimpleNamespace(
                index=index,
                generation=SimpleNamespace(midi_path=str(midi_path)),
                loop=f"loop {index}",
            )
        )
    batch = SimpleNamespace(
        status="complete",
        items=tuple(items),
        failures=(),
        metadata=SimpleNamespace(
            messages=[{"role": "assistant", "content": "batch"}], cost=0.2
        ),
        diagnostic=None,
    )
    engine = RecordingEngine(batch)
    adapter = EvalEngineAdapter(tmp_path / "core-artifacts", engine=engine)

    loops, messages, cost = adapter.generate_variations(
        description="warm chords",
        key="D",
        scale="minor",
        model="local-test",
        provider="Ollama",
        count=2,
        temperature=0.0,
        use_thinking=False,
        effort=None,
    )

    assert engine.requests == [
        VariationGenerationRequest(
            key="D",
            scale="minor",
            description="warm chords",
            model="local-test",
            provider="Ollama",
            count=2,
            temperature=0.0,
            use_thinking=False,
            effort="low",
            render_audio=False,
        )
    ]
    assert all(isinstance(midi, MidiFile) for midi, _ in loops)
    assert [loop for _, loop in loops] == ["loop 0", "loop 1"]
    assert messages == batch.metadata.messages
    assert cost == 0.2


def test_eval_engine_adapter_keeps_cost_and_messages_of_a_failed_batch(tmp_path):
    messages = [{"role": "assistant", "content": "two loops"}]
    batch = VariationBatchResult(
        metadata=VariationBatchMetadata(
            batch_id="batch",
            model="local-test",
            provider="Ollama",
            requested_count=3,
            received_count=2,
            messages=messages,
            cost=0.06,
        ),
        diagnostic=VariationDiagnostic(
            code="wrong_count",
            message="Provider returned 2 variations; expected 3.",
        ),
    )
    adapter = EvalEngineAdapter(tmp_path, engine=RecordingEngine(batch))

    with pytest.raises(
        evaluator_module.VariationBatchError, match="returned 2 variations"
    ) as raised:
        adapter.generate_variations(
            description="warm chords",
            key="D",
            scale="minor",
            model="local-test",
            provider="Ollama",
            count=3,
            temperature=0.0,
            use_thinking=False,
            effort=None,
        )
    assert raised.value.messages == messages
    assert raised.value.cost == 0.06


def _run_batch_evaluation(monkeypatch, tmp_path, adapter_class, batch_size=3):
    monkeypatch.setattr(evaluator_module, "EvalEngineAdapter", adapter_class)
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    monkeypatch.setattr(
        evaluator, "_resolve_models", lambda models, logger: [("Ollama", "local")]
    )
    summary = evaluator.evaluate(
        cases=[EvaluationCase("Warm", "warm loop", {}, scales=["major"])],
        roots=["C"],
        models="local",
        run_name="batch",
        batch_size=batch_size,
    )
    run_path = tmp_path / "evaluations" / summary["run_id"]
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (run_path / "results").glob("*/test_results.json")
    ]
    return run_path, sorted(results, key=lambda result: result["batch"]["index"])


def test_batch_size_scores_each_loop_of_the_batch(monkeypatch, tmp_path):
    counts = []

    class BatchAdapter:
        def __init__(self, output_dir, prompt_override=None):
            pass

        def generate_variations(self, **kwargs):
            counts.append(kwargs["count"])
            loops = [
                (
                    MidiFile(),
                    SimpleNamespace(
                        model_dump_json=lambda indent=None, n=n: json.dumps({"n": n})
                    ),
                )
                for n in range(kwargs["count"])
            ]
            return loops, [{"role": "assistant", "content": "batch"}], 0.3

    run_path, results = _run_batch_evaluation(monkeypatch, tmp_path, BatchAdapter)

    assert counts == [3]
    assert [result["batch"] for result in results] == [
        {"index": index, "size": 3} for index in range(3)
    ]
    assert len({result["task_id"] for result in results}) == 3
    assert all(result["metrics"]["cost"] == pytest.approx(0.1) for result in results)
    # Each loop carries the batch latency, and the run total counts the batch once.
    assert sum(r["metrics"]["attempt_latency"] for r in results) == pytest.approx(
        results[0]["metrics"]["api_latency"]
    )
    loops = [
        json.loads(
            (run_path / "results" / result["task_id"] / "loop.json").read_text(
                encoding="utf-8"
            )
        )
        for result in results
    ]
    assert loops == [{"n": 0}, {"n": 1}, {"n": 2}]
    config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    assert config["batch_size"] == 3
    assert all(result["case_name"] == "Warm" for result in results)


def test_failed_batch_records_a_failure_for_every_requested_loop(monkeypatch, tmp_path):
    class FailingBatchAdapter:
        def __init__(self, output_dir, prompt_override=None):
            pass

        def generate_variations(self, **kwargs):
            raise evaluator_module.VariationBatchError(
                "wrong count", [{"role": "assistant", "content": "two loops"}], 0.06
            )

    run_path, results = _run_batch_evaluation(
        monkeypatch, tmp_path, FailingBatchAdapter
    )

    assert [result["batch"]["index"] for result in results] == [0, 1, 2]
    assert all(
        result["tests"]["overall_status"] == "generation_error"
        and result["schema_version"] == 1
        and result["case_name"] == "Warm"
        and result["error"] == "Variation batch failed: wrong count"
        and result["metrics"]["cost"] == pytest.approx(0.02)
        for result in results
    )
    saved = [
        json.loads(
            (run_path / "results" / r["task_id"] / "messages.json").read_text(
                encoding="utf-8"
            )
        )
        for r in results
    ]
    assert saved == [[{"role": "assistant", "content": "two loops"}]] * 3


def _core_loop():
    return Loop.model_validate(
        {
            f"Bar_{n}": {
                "num": n,
                "notes": [
                    {
                        "pitch": "C",
                        "octave": 4,
                        "velocity": 90,
                        "time": {"start_beat": 1, "duration": 4},
                    }
                ],
                "chords": [],
            }
            for n in range(1, 5)
        }
    )


def test_unsaved_loop_keeps_its_paid_response(monkeypatch, tmp_path):
    messages = [{"role": "assistant", "content": "loop"}]
    loop = _core_loop()
    monkeypatch.setattr(
        "conductor_core.engine.routing.generate_midi",
        lambda **kwargs: SimpleNamespace(
            loop=loop, messages=messages, cost=0.25, provider="Ollama"
        ),
    )

    def deny_write(self, *args, **kwargs):
        raise PermissionError("folder denies writes")

    monkeypatch.setattr(
        "conductor_core.storage.FilesystemArtifactStore.finalize_generation",
        deny_write,
    )
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")
    monkeypatch.setattr(
        evaluator, "_resolve_models", lambda models, logger: [("Ollama", "test")]
    )

    summary = evaluator.evaluate(
        cases=[EvaluationCase("Warm", "warm loop", {}, scales=["major"])],
        roots=["C"],
        models="test",
        run_name="unsaved",
    )

    run_path = tmp_path / "evaluations" / summary["run_id"]
    (result_dir,) = (run_path / "results").iterdir()
    result = json.loads((result_dir / "test_results.json").read_text("utf-8"))
    assert result["tests"]["overall_status"] == "generation_error"
    assert "PermissionError: folder denies writes" in result["error"]
    assert result["metrics"]["cost"] == 0.25
    assert summary["totals"]["total_cost"] == 0.25
    assert json.loads((result_dir / "messages.json").read_text("utf-8")) == messages
    saved_loop = (result_dir / "loop.json").read_text("utf-8")
    assert Loop.model_validate_json(saved_loop) == loop
    assert not (result_dir / "loop.mid").exists()
    log = (run_path / "run.log").read_text("utf-8")
    assert "error_type=PermissionError" in log


@pytest.mark.parametrize("unsaved", [{1}, {0, 1, 2}])
def test_unsaved_batch_loops_do_not_discard_saved_ones(monkeypatch, tmp_path, unsaved):
    loop = _core_loop()
    monkeypatch.setattr(
        "conductor_core.engine.routing.generate_variations",
        lambda **kwargs: SimpleNamespace(
            variations=(loop,) * 3,
            messages=[{"role": "assistant", "content": "batch"}],
            usage=None,
            cost=0.3,
            provider="Ollama",
        ),
    )
    finalize = FilesystemArtifactStore.finalize_generation
    calls = iter(range(3))

    def deny_some_writes(self, *args, **kwargs):
        if next(calls) in unsaved:
            raise PermissionError("folder denies writes")
        return finalize(self, *args, **kwargs)

    monkeypatch.setattr(
        FilesystemArtifactStore, "finalize_generation", deny_some_writes
    )

    run_path, results = _run_batch_evaluation(monkeypatch, tmp_path, EvalEngineAdapter)

    assert [result["batch"]["index"] for result in results] == [0, 1, 2]
    for index, result in enumerate(results):
        failed = index in unsaved
        status = result["tests"]["overall_status"]
        assert status == ("generation_error" if failed else "passed")
        assert bool(result["error"]) is failed
        assert result["metrics"]["cost"] == pytest.approx(0.1)
        assert (result["metrics"]["api_latency"] is None) is failed
        result_dir = run_path / "results" / result["task_id"]
        assert (result_dir / "loop.json").exists()
        assert (result_dir / "loop.mid").exists() is not failed
    log = (run_path / "run.log").read_text("utf-8")
    assert log.count("See error in this task's test_results.json") == len(unsaved)


@pytest.mark.parametrize("batch_size", [1, 9])
def test_batch_size_outside_core_limits_is_rejected_before_the_run(
    tmp_path, batch_size
):
    evaluator = Evaluator(output_dir=tmp_path / "evaluations")

    with pytest.raises(ValueError, match="between 2 and 8"):
        evaluator.evaluate(
            cases=[EvaluationCase("Warm", "warm loop", {})],
            roots=["C"],
            models="local",
            run_name="batch",
            batch_size=batch_size,
        )
    assert not (tmp_path / "evaluations").exists()
