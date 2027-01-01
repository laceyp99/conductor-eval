"""Named musical expectations checked before a run can start."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from inspect import Parameter, signature

from mido import MidiFile

from conductor_eval import checks

SCHEMA_VERSION = 1
AVAILABLE_TESTS = {
    "scale": checks.scale_test,
    "duration": checks.duration_test,
    "monophony": checks.monophony_test,
    "polyphony": checks.polyphony_test,
    "chord_progression": checks.chord_progression_test,
    "harmonic_rhythm": checks.harmonic_rhythm_test,
    "chord_event_positions": checks.chord_event_positions_test,
    "chord_spans": checks.chord_spans_test,
    "chord_release": checks.chord_release_test,
    "chord_roll": checks.chord_roll_test,
}
DEFAULT_SCALES = ("major", "minor")


@dataclass(frozen=True)
class EvaluationCase:
    """One named prompt and its explicit check arguments, shared across roots."""

    name: str
    prompt: str
    test_params: dict[str, dict]
    scales: Sequence[str] = DEFAULT_SCALES

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Case name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError(f"Case {self.name!r} needs a non-empty prompt")
        if not isinstance(self.scales, (list, tuple)) or not self.scales:
            raise ValueError("Case scales must be a non-empty list or tuple")
        if not all(isinstance(scale, str) for scale in self.scales):
            raise ValueError("Case scales must be strings")
        scales = tuple(scale.strip().lower() for scale in self.scales)
        if len(set(scales)) != len(scales):
            raise ValueError("Case scales must be unique")
        if any(scale not in DEFAULT_SCALES for scale in scales):
            raise ValueError("Case scales must be major or minor")
        object.__setattr__(self, "scales", scales)

        if not isinstance(self.test_params, dict):
            raise ValueError("test_params must be a dictionary keyed by test name")
        resolved = {}
        # Core creates MidiFile() at its default resolution. Running the same
        # checks on empty input validates arguments without generating notes.
        midi = MidiFile()
        for name, params in self.test_params.items():
            if name not in AVAILABLE_TESTS:
                raise ValueError(f"Unknown test {name!r} in case {self.name!r}")
            if not isinstance(params, dict):
                raise ValueError(f"test_params[{name!r}] must be a dictionary")
            check = AVAILABLE_TESTS[name]
            # Persist defaults so a later change to a check cannot change the
            # meaning of an existing run. Cases may reuse a dict across checks.
            defaults = {
                key: arg.default
                for key, arg in signature(check).parameters.items()
                if arg.default is not Parameter.empty
            }
            resolved[name] = deepcopy({**defaults, **params})
            try:
                if name in ("scale", "chord_progression"):
                    for scale in scales:
                        check(midi, "C", scale, **params)
                else:
                    check(midi, **params)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Case {self.name!r}, {name}: {exc}") from exc
        object.__setattr__(self, "test_params", resolved)

    @property
    def tests(self) -> list[str]:
        """Name the checks to run: the mandatory scale check, then the others."""
        return ["scale", *(name for name in self.test_params if name != "scale")]


def validate_cases(cases: Sequence[EvaluationCase]) -> list[EvaluationCase]:
    """Revalidate and snapshot nested arguments that callers could have edited."""
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError(
            "cases must be a non-empty list or tuple of EvaluationCase objects"
        )
    validated = []
    names = set()
    for case in cases:
        if not isinstance(case, EvaluationCase):
            raise ValueError("Each case must be an EvaluationCase")
        key = case.name.casefold()
        if key in names:
            raise ValueError(f"Duplicate case name: {case.name!r}")
        names.add(key)
        validated.append(replace(case))
    return validated
