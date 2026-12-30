import re
from collections import Counter

from conductor_core.music import (
    DURATION_BEATS,
    SCALE_INTERVALS,
    note_name_to_pitch_class,
)

from conductor_eval.midi import (
    beats_to_ticks,
    calculate_polyphony_profile,
    extract_note_intervals,
    ticks_to_beats,
)

_ROMAN_DEGREES = {
    "I": 0,
    "II": 1,
    "III": 2,
    "IV": 3,
    "V": 4,
    "VI": 5,
    "VII": 6,
}
# Semitones above the root (third, fifth, seventh) to the numeral's suffix.
_SEVENTH_SUFFIXES = {(4, 7, 11): "maj7", (3, 7, 10): "7", (4, 7, 10): "7"}


def scale_test(midi, root, scale):
    """
    Test whether all note events in a MIDI file belong to the specified scale.

    Args:
        midi (MidiFile): The MIDI file to check.
        root (str): The root note (e.g., "C", "D#", etc.).
        scale (str): A Core scale name, case-insensitive: "major", "minor",
            "harmonic minor" or "melodic minor".

    Returns:
        dict: A dictionary containing the total number of notes, number of correct notes,
              number of incorrect notes, and lists of correct and incorrect pitch classes.

    Raises:
        ValueError: If the provided root note or scale mode is invalid.
    """
    # Validate root and scale.
    try:
        root_pc = note_name_to_pitch_class(root)
    except ValueError as exc:
        raise ValueError(f"Invalid root note: {root}") from exc
    if scale.lower() not in SCALE_INTERVALS:
        raise ValueError(f"Invalid scale mode: {scale.lower()}")

    # Determine the acceptable pitch classes for the given scale.
    acceptable_pcs = [
        (root_pc + interval) % 12 for interval in SCALE_INTERVALS[scale.lower()]
    ]

    correct = 0
    incorrect = 0
    total = 0
    correct_pitches = set()
    incorrect_pitches = set()

    # Only completed notes provide substantive evidence. This keeps dangling
    # note-on events in malformed or truncated MIDI from producing a scale pass.
    for note in extract_note_intervals(midi):
        pitch_class = note.pitch % 12
        total += 1
        if pitch_class in acceptable_pcs:
            correct += 1
            correct_pitches.add(pitch_class)
        else:
            incorrect += 1
            incorrect_pitches.add(pitch_class)

    return {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "pitches": {
            "correct": list(correct_pitches),
            "incorrect": list(incorrect_pitches),
        },
    }


def duration_test(midi, duration):
    """Test whether all note events in a MIDI file have the specified duration.

    Args:
        midi (MidiFile): The MIDI file to check.
        duration (str): The expected duration name, such as "quarter".

    Returns:
        dict: A dictionary containing the total number of notes, number of correct notes,
              number of incorrect notes, and a dictionary of incorrect note lengths.

    Raises:
        ValueError: If duration is not one of Core's duration names.
    """
    if duration not in DURATION_BEATS:
        raise ValueError(f"Invalid duration: {duration}")

    ticks_per_beat = midi.ticks_per_beat
    expected_ticks = beats_to_ticks(
        DURATION_BEATS[duration], ticks_per_beat, "duration"
    )

    total = 0
    correct = 0
    incorrect = 0
    incorrect_lengths = {}

    for note in extract_note_intervals(midi):
        total += 1
        if note.duration_ticks != expected_ticks:
            incorrect += 1
            ratio = ticks_to_beats(note.duration_ticks, ticks_per_beat, "note_duration")
            incorrect_lengths[ratio] = incorrect_lengths.get(ratio, 0) + 1
        else:
            correct += 1
    return {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "lengths": incorrect_lengths,
    }


def monophony_test(midi):
    """Test whether no completed notes overlap anywhere in the MIDI file."""
    profile = calculate_polyphony_profile(midi)
    passed = profile["max_polyphony"] <= 1
    return {
        "passed": passed,
        **profile,
    }


def polyphony_test(midi, min_voices=2):
    """Test whether the MIDI reaches a requested number of simultaneous voices."""
    if (
        not isinstance(min_voices, int)
        or isinstance(min_voices, bool)
        or min_voices < 2
    ):
        raise ValueError("min_voices must be an integer greater than or equal to 2")

    profile = calculate_polyphony_profile(midi)
    passed = profile["max_polyphony"] >= min_voices
    return {
        "passed": passed,
        "min_voices": min_voices,
        **profile,
    }


def _resolve_diatonic_chords(root, scale, progression):
    """Resolve Roman numerals to the pitch classes of the chords they name.

    A plain numeral is a triad. A ``7`` or ``maj7`` suffix (``ii7``, ``Imaj7``)
    adds the scale's seventh and has to match the chord the scale gives, so
    ``I7`` is an error in major rather than being graded as ``Imaj7``.
    """
    try:
        root_pc = note_name_to_pitch_class(root)
    except ValueError:
        raise ValueError(f"Invalid root note: {root}") from None

    scale_name = scale.lower()
    if scale_name not in {"major", "minor"}:
        raise ValueError("Chord progression checks support major and minor scales")
    if not isinstance(progression, list) or not progression:
        raise ValueError("progression must be a non-empty list of Roman numerals")

    scale_pcs = [(root_pc + interval) % 12 for interval in SCALE_INTERVALS[scale_name]]
    resolved = []
    for numeral in progression:
        match = (
            re.fullmatch(r"([IV]+)(maj7|7)?", numeral, re.IGNORECASE)
            if isinstance(numeral, str)
            else None
        )
        if match is None or match[1].upper() not in _ROMAN_DEGREES:
            supported = ", ".join(_ROMAN_DEGREES)
            raise ValueError(
                f"Unsupported Roman numeral {numeral!r}; expected one of: {supported}, "
                "optionally followed by 7 or maj7"
            )
        degree = _ROMAN_DEGREES[match[1].upper()]
        tones = [scale_pcs[(degree + step) % 7] for step in (0, 2, 4, 6)]
        if match[2] is None:
            resolved.append((numeral, set(tones[:3])))
            continue
        suffix = _SEVENTH_SUFFIXES.get(tuple((t - tones[0]) % 12 for t in tones[1:]))
        if match[2].lower() != suffix:
            expected = f"use {match[1]}{suffix}" if suffix else "half-diminished"
            raise ValueError(
                f"{numeral!r} is not the {scale_name} scale's seventh chord on that "
                f"degree ({expected})"
            )
        resolved.append((numeral, set(tones)))
    return resolved


def _split_chord_from_melody(notes):
    """Pick one span's chord out of the notes that start in it.

    Core writes chords and melody to the same track, so the chord is found by
    how its notes start and end:

    - The largest group of notes ending together sets the chord's release. On a
      tie, the later release wins.
    - A note cut short because its pitch is struck again may still belong,
      since MIDI can't hold one pitch twice.
    - If two or more of those notes start together first, the chord is a block
      and later notes are melody. Otherwise it is rolled and all of them count.

    Returns ``(chord, cut, struck)``: the chord's notes, the subset cut short by
    a repeat, and every note struck on the chord's first tick. A melody note on
    that tick can replace the chord's copy of the same pitch, so ``struck``
    shows tones missing from ``chord``.
    """
    if not notes:
        return [], [], []
    starts = {(note.pitch, note.start_tick) for note in notes}
    releases = {}
    for note in notes:
        releases.setdefault(note.end_tick, []).append(note)
    release = max(releases, key=lambda tick: (len(releases[tick]), tick))
    cut = [
        note
        for note in notes
        if note.end_tick < release and (note.pitch, note.end_tick) in starts
    ]
    chord = releases[release] + cut
    first = min(note.start_tick for note in chord)
    block = [note for note in chord if note.start_tick == first]
    if len(block) >= 2:
        chord = block
    return (
        chord,
        [note for note in cut if note in chord],
        [note for note in notes if note.start_tick == first],
    )


def chord_progression_test(
    midi,
    root,
    scale,
    progression,
    beats_per_chord=4,
    strict=True,
):
    """Test the diatonic chord played in each fixed harmonic span.

    Roman-numeral case is treated as a scale-degree label. Chord quality is
    derived from the selected scale so all expected tones remain diatonic.
    Plain numerals name triads; ``ii7``, ``V7``, or ``Imaj7`` name the scale's
    seventh chord, and then a missing seventh fails.

    Block, rolled, and bass-first chords all pass, and a melody over the chord
    is ignored; see ``_split_chord_from_melody``. A melody note held with the
    chord from its first tick to its release can't be told apart from a chord
    tone, so it counts as one. How long the chord lasts is left to
    ``chord_release``.

    Only notes that start inside a span count toward it, as in the span
    checks. A chord held over from an earlier span leaves the later span
    empty, and a chord that enters early counts toward the earlier span.
    Unlike the span checks, notes starting after the last span are ignored.

    ``strict`` also fails a span whose chord has tones the numeral doesn't name.
    """
    if not isinstance(strict, bool):
        raise ValueError("strict must be a boolean")
    chord_ticks = beats_to_ticks(
        beats_per_chord, midi.ticks_per_beat, "beats_per_chord"
    )
    if chord_ticks == 0:
        raise ValueError("beats_per_chord must be greater than zero")

    expected_chords = _resolve_diatonic_chords(root, scale, progression)
    intervals = extract_note_intervals(midi)
    bar_results = []

    for index, (numeral, expected_pcs) in enumerate(expected_chords):
        onset_tick = index * chord_ticks
        chord, cut, struck = _split_chord_from_melody(
            [
                note
                for note in intervals
                if onset_tick <= note.start_tick < onset_tick + chord_ticks
            ]
        )
        # A cut or replaced note may be melody, so it can supply a named tone
        # but never counts as an extra one.
        held_pcs = {note.pitch % 12 for note in chord if note not in cut}
        maybe_pcs = {note.pitch % 12 for note in [*cut, *struck]}
        actual_pcs = held_pcs | (maybe_pcs & expected_pcs)
        missing = expected_pcs - actual_pcs
        extra = actual_pcs - expected_pcs
        passed = not missing and (not strict or not extra)
        bar_results.append(
            {
                "bar": index + 1,
                "numeral": numeral,
                "onset_beat": ticks_to_beats(onset_tick, midi.ticks_per_beat),
                "expected_pitch_classes": sorted(expected_pcs),
                "actual_pitch_classes": sorted(actual_pcs),
                "missing_pitch_classes": sorted(missing),
                "extra_pitch_classes": sorted(extra),
                "passed": passed,
            }
        )

    return {
        "passed": all(bar["passed"] for bar in bar_results),
        "strict": strict,
        "bars": bar_results,
    }


def harmonic_rhythm_test(midi, expected_onsets):
    """Test that notes begin at every expected beat position and nowhere else."""
    if not isinstance(expected_onsets, list) or not expected_onsets:
        raise ValueError("expected_onsets must be a non-empty list")
    expected_ticks = {
        beats_to_ticks(beat, midi.ticks_per_beat, "expected_onsets")
        for beat in expected_onsets
    }
    if len(expected_ticks) != len(expected_onsets):
        raise ValueError("expected_onsets must contain unique beat positions")

    actual_ticks = {note.start_tick for note in extract_note_intervals(midi)}
    missing_ticks = expected_ticks - actual_ticks
    unexpected_ticks = actual_ticks - expected_ticks

    def to_beats(ticks):
        return [ticks_to_beats(tick, midi.ticks_per_beat) for tick in sorted(ticks)]

    return {
        "passed": not missing_ticks and not unexpected_ticks,
        "expected_onsets": to_beats(expected_ticks),
        "actual_onsets": to_beats(actual_ticks),
        "missing_onsets": to_beats(missing_ticks),
        "unexpected_onsets": to_beats(unexpected_ticks),
    }


def chord_event_positions_test(midi, expected_starts, expected_ends):
    """Test that notes use every expected start/end beat pair and no others."""
    if not isinstance(expected_starts, list) or not isinstance(expected_ends, list):
        raise ValueError("expected_starts and expected_ends must be lists")
    if not expected_starts or len(expected_starts) != len(expected_ends):
        raise ValueError(
            "expected_starts and expected_ends must have the same non-zero length"
        )

    expected_pairs = set()
    for start, end in zip(expected_starts, expected_ends, strict=True):
        start_tick = beats_to_ticks(start, midi.ticks_per_beat, "expected_starts")
        end_tick = beats_to_ticks(end, midi.ticks_per_beat, "expected_ends")
        if end_tick <= start_tick:
            raise ValueError("Every expected end must be later than its start")
        expected_pairs.add((start_tick, end_tick))
    if len(expected_pairs) != len(expected_starts):
        raise ValueError("Expected start/end pairs must be unique")

    intervals = extract_note_intervals(midi)
    actual_pairs = {(note.start_tick, note.end_tick) for note in intervals}
    missing_pairs = expected_pairs - actual_pairs
    unexpected_pairs = actual_pairs - expected_pairs

    def serialize(pairs):
        return [
            {
                "start_beat": ticks_to_beats(start, midi.ticks_per_beat),
                "end_beat": ticks_to_beats(end, midi.ticks_per_beat),
            }
            for start, end in sorted(pairs)
        ]

    return {
        "passed": bool(intervals) and not missing_pairs and not unexpected_pairs,
        "expected_positions": serialize(expected_pairs),
        "actual_positions": serialize(actual_pairs),
        "missing_positions": serialize(missing_pairs),
        "unexpected_positions": serialize(unexpected_pairs),
    }


def _notes_by_chord_span(midi, beats_per_chord, chord_count):
    """Group completed notes by the chord span they start in.

    Returns the span length in ticks, one note list per span, the number of
    notes starting after the last span, and the total number of notes.
    """
    if not isinstance(chord_count, int) or isinstance(chord_count, bool):
        raise ValueError("chord_count must be a positive integer")
    if chord_count < 1:
        raise ValueError("chord_count must be a positive integer")
    span_ticks = beats_to_ticks(beats_per_chord, midi.ticks_per_beat, "beats_per_chord")
    if span_ticks == 0:
        raise ValueError("beats_per_chord must be greater than zero")

    spans = [[] for _ in range(chord_count)]
    outside = 0
    intervals = extract_note_intervals(midi)
    for note in intervals:
        index = note.start_tick // span_ticks
        if index < chord_count:
            spans[index].append(note)
        else:
            outside += 1
    return span_ticks, spans, outside, len(intervals)


def _span_bounds(index, span_ticks, ticks_per_beat):
    return {
        "span": index + 1,
        "start_beat": ticks_to_beats(index * span_ticks, ticks_per_beat),
        "end_beat": ticks_to_beats((index + 1) * span_ticks, ticks_per_beat),
    }


def chord_spans_test(midi, beats_per_chord, chord_count, min_voices=3):
    """Test that every chord span holds a chord that starts inside it.

    A span passes when at least ``min_voices`` of the notes starting inside it
    sound together at some moment, so block, rolled, and re-struck chords all
    pass. Notes held over from an earlier span never count toward a later one,
    and a note starting after the last span fails the check.
    """
    if (
        not isinstance(min_voices, int)
        or isinstance(min_voices, bool)
        or min_voices < 2
    ):
        raise ValueError("min_voices must be an integer greater than or equal to 2")
    span_ticks, spans, outside, total = _notes_by_chord_span(
        midi, beats_per_chord, chord_count
    )

    span_results = []
    for index, notes in enumerate(spans):
        # The most notes sounding together always occurs at some note's start.
        max_voices = max(
            (
                sum(
                    other.start_tick <= note.start_tick < other.end_tick
                    for other in notes
                )
                for note in notes
            ),
            default=0,
        )
        span_results.append(
            {
                **_span_bounds(index, span_ticks, midi.ticks_per_beat),
                "notes": len(notes),
                "max_voices": max_voices,
                "passed": max_voices >= min_voices,
            }
        )

    return {
        "passed": outside == 0 and all(span["passed"] for span in span_results),
        "min_voices": min_voices,
        "total_notes": total,
        "outside_notes": outside,
        "spans": span_results,
    }


def chord_release_test(midi, beats_per_chord, chord_count):
    """Test that every span's chord ends exactly when the span ends.

    Tones may enter late, as in a rolled chord, but all release at the chord
    change. A melody over a single chord is ignored, and so is a chord tone cut
    short because the melody repeats its pitch. If the span has no chord of
    three or more notes, or strikes more than one, every note must end with the
    span. A note starting after the last span counts as wrong.
    """
    span_ticks, spans, outside, total = _notes_by_chord_span(
        midi, beats_per_chord, chord_count
    )

    span_results = []
    incorrect = outside
    for index, notes in enumerate(spans):
        span_end = (index + 1) * span_ticks
        chord, cut, struck = _split_chord_from_melody(notes)
        others = Counter(note.start_tick for note in notes if note not in chord)
        restruck = max(others.values(), default=0) >= 3
        if len({note.pitch for note in [*chord, *struck]}) >= 3 and not restruck:
            graded = [note for note in chord if note not in cut]
        else:
            graded = notes
        wrong = [note.end_tick for note in graded if note.end_tick != span_end]
        incorrect += len(wrong)
        span_results.append(
            {
                **_span_bounds(index, span_ticks, midi.ticks_per_beat),
                "notes": len(notes),
                "wrong_end_beats": [
                    ticks_to_beats(tick, midi.ticks_per_beat)
                    for tick in sorted(set(wrong))
                ],
                "passed": not wrong,
            }
        )

    return {
        "passed": total > 0 and incorrect == 0,
        "total": total,
        "correct": total - incorrect,
        "incorrect": incorrect,
        "outside_notes": outside,
        "spans": span_results,
    }


def chord_roll_test(midi, beats_per_chord, chord_count):
    """Test that every chord span is staggered rather than struck as a block.

    A span passes when its chord's notes begin at two or more different times.
    The chord is found as in ``chord_progression`` (see
    ``_split_chord_from_melody``), so a melody over a block chord doesn't make
    it pass, and neither does a block chord struck twice. The spacing between
    entries is not graded. Pair it with ``chord_spans`` and ``chord_release``
    so the staggered tones still stack into one chord per span. A note
    starting after the last span fails the check.
    """
    span_ticks, spans, outside, total = _notes_by_chord_span(
        midi, beats_per_chord, chord_count
    )

    span_results = []
    for index, notes in enumerate(spans):
        chord, _, _ = _split_chord_from_melody(notes)
        entries = sorted({note.start_tick for note in chord})
        span_results.append(
            {
                **_span_bounds(index, span_ticks, midi.ticks_per_beat),
                "notes": len(notes),
                "entry_beats": [
                    ticks_to_beats(tick, midi.ticks_per_beat) for tick in entries
                ],
                "passed": len(entries) >= 2,
            }
        )

    return {
        "passed": outside == 0 and all(span["passed"] for span in span_results),
        "total_notes": total,
        "outside_notes": outside,
        "spans": span_results,
    }
