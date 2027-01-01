"""Exercise the public examples without creating runs or contacting Ollama."""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
from conductor_core.music import get_model_info

from conductor_eval import DIRECT_EVALUATION_CONFIRMATION

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.mark.parametrize("script", ["test_eval.py", "chord_progression_eval.py"])
def test_local_examples_require_direct_execution(script):
    path = SCRIPTS / script
    with patch("conductor_eval.Evaluator") as evaluator:
        runpy.run_path(str(path))
        evaluator.assert_not_called()
        runpy.run_path(str(path), run_name="__main__")

    evaluate = evaluator.return_value.evaluate
    evaluate.assert_called_once()
    args = evaluate.call_args.kwargs
    cases = args["cases"]
    tasks = (
        sum(len(case.scales) for case in cases)
        * len(args["roots"])
        * len(args["models"])
    )
    if script == "chord_progression_eval.py":
        assert args["models"] == ["llama3.2:1b"]
        assert tasks == 4
        assert {case.scales for case in cases} == {("major",), ("minor",)}
        for case in cases:
            progression = case.test_params["chord_progression"]["progression"]
            assert len(progression) == 4
            assert "-".join(progression) in case.prompt
    else:
        assert args["models"] == ["llama3.2:1b", "granite4.1:3b"]
        assert tasks == 8
        assert cases[0].test_params["duration"]["duration"] == "quarter"


def test_cloud_script_needs_confirmation_and_names_known_models(monkeypatch):
    def run(reply):
        monkeypatch.setattr("builtins.input", lambda _prompt: reply)
        runpy.run_path(str(SCRIPTS / "cloud_eval.py"), run_name="__main__")

    with patch("conductor_eval.Evaluator") as evaluator:
        with pytest.raises(SystemExit) as stopped:
            run("")
        assert stopped.value.code == 1
        evaluator.assert_not_called()

        run(DIRECT_EVALUATION_CONFIRMATION)

    requested = evaluator.return_value.evaluate.call_args.kwargs["models"]
    known = {name for models in get_model_info()["models"].values() for name in models}
    assert set(requested) <= known
