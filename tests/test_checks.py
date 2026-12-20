import pytest
from mido import Message, MidiFile, MidiTrack

from conductor_eval.checks import (
    chord_event_positions_test,
    chord_progression_test,
    chord_release_test,
    chord_roll_test,
    chord_spans_test,
    duration_test,
    harmonic_rhythm_test,
    monophony_test,
    polyphony_test,
    scale_test,
)

PROGRESSION = ["I", "V", "vi", "IV"]
EXPECTED_ONSETS = [0, 4, 8, 12]
EXPECTED_ENDS = [4, 8, 12, 16]
MAJOR_CHORDS = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]]
WHOLE_BAR_SPANS = {"beats_per_chord": 4, "chord_count": 4}


def make_midi(*tracks):
    midi = MidiFile(ticks_per_beat=480)
    for messages in tracks:
        track = MidiTrack(messages)
        midi.tracks.append(track)
    return midi


def make_timed_midi(notes):
    """Build one MIDI track from (pitch, start beat, end beat) tuples."""
    midi = MidiFile(ticks_per_beat=480)
    events = []
    for pitch, start_beat, end_beat in notes:
        events.append((int(start_beat * 480), 1, "note_on", pitch))
        events.append((int(end_beat * 480), 0, "note_off", pitch))
    events.sort()

    track = MidiTrack()
    previous_tick = 0
    for tick, _, event_type, pitch in events:
        velocity = 80 if event_type == "note_on" else 0
        track.append(
            Message(
                event_type,
                note=pitch,
                velocity=velocity,
                time=tick - previous_tick,
            )
        )
        previous_tick = tick
    midi.tracks.append(track)
    return midi


def block_chord_notes(chords):
    return [
        (pitch, bar * 4, (bar + 1) * 4)
        for bar, chord in enumerate(chords)
        for pitch in chord
    ]


def run_harmonic_checks(midi, root, scale):
    return {
        "scale": scale_test(midi, root, scale),
        "chords": chord_progression_test(
            midi,
            root=root,
            scale=scale,
            progression=PROGRESSION,
        ),
        "rhythm": harmonic_rhythm_test(midi, expected_onsets=EXPECTED_ONSETS),
        "positions": chord_event_positions_test(
            midi,
            expected_starts=EXPECTED_ONSETS,
            expected_ends=EXPECTED_ENDS,
        ),
        "polyphony": polyphony_test(midi, min_voices=3),
    }


def test_monophony_test_passes_for_sequential_notes():
    midi = make_midi(
        [
            Message("note_on", note=60, velocity=80, time=0),
            Message("note_off", note=60, velocity=0, time=480),
            Message("note_on", note=62, velocity=80, time=0),
            Message("note_off", note=62, velocity=0, time=480),
        ]
    )

    result = monophony_test(midi)

    assert result["passed"] is True
    assert result["max_polyphony"] == 1


def test_scale_test_ignores_incomplete_notes():
    midi = make_midi(
        [
            Message("note_on", note=60, velocity=80, time=0),
            Message("note_on", note=61, velocity=80, time=480),
            Message("note_off", note=61, velocity=0, time=480),
        ]
    )

    result = scale_test(midi, "C", "major")

    assert result["total"] == 1
    assert result["correct"] == 0
    assert result["incorrect"] == 1
    assert result["pitches"] == {"correct": [], "incorrect": [1]}


def test_duration_test_pairs_same_pitch_notes_by_channel():
    midi = make_midi(
        [
            Message("note_on", channel=0, note=60, velocity=80, time=0),
            Message("note_on", channel=1, note=60, velocity=80, time=240),
            Message("note_off", channel=0, note=60, velocity=0, time=480),
            Message("note_on", channel=1, note=60, velocity=0, time=0),
        ]
    )

    result = duration_test(midi, "quarter")

    assert result == {
        "total": 2,
        "correct": 1,
        "incorrect": 1,
        "lengths": {1.5: 1},
    }


def test_duration_test_pairs_same_channel_retriggers_fifo():
    midi = make_midi(
        [
            Message("note_on", channel=0, note=60, velocity=80, time=0),
            Message("note_on", channel=0, note=60, velocity=80, time=240),
            Message("note_off", channel=0, note=60, velocity=0, time=240),
            Message("note_on", channel=0, note=60, velocity=0, time=240),
        ]
    )

    result = duration_test(midi, "quarter")

    assert result == {
        "total": 2,
        "correct": 2,
        "incorrect": 0,
        "lengths": {},
    }


def test_monophony_test_detects_overlap_across_tracks():
    midi = make_midi(
        [
            Message("note_on", note=60, velocity=80, time=0),
            Message("note_off", note=60, velocity=0, time=480),
        ],
        [
            Message("note_on", note=67, velocity=80, time=240),
            Message("note_off", note=67, velocity=0, time=480),
        ],
    )

    result = monophony_test(midi)

    assert result["passed"] is False
    assert result["max_polyphony"] == 2


def test_polyphony_test_passes_for_requested_voice_count():
    midi = make_midi(
        [
            Message("note_on", note=60, velocity=80, time=0),
            Message("note_on", note=64, velocity=80, time=0),
            Message("note_on", note=67, velocity=80, time=0),
            Message("note_off", note=60, velocity=0, time=480),
            Message("note_off", note=64, velocity=0, time=0),
            Message("note_off", note=67, velocity=0, time=0),
        ]
    )

    result = polyphony_test(midi, min_voices=3)

    assert result["passed"] is True
    assert result["max_polyphony"] == 3
    assert result["min_voices"] == 3


def test_polyphony_test_fails_below_requested_voice_count():
    midi = make_midi(
        [
            Message("note_on", note=60, velocity=80, time=0),
            Message("note_on", note=67, velocity=80, time=0),
            Message("note_off", note=60, velocity=0, time=480),
            Message("note_off", note=67, velocity=0, time=0),
        ]
    )

    result = polyphony_test(midi, min_voices=3)

    assert result["passed"] is False
    assert result["max_polyphony"] == 2


@pytest.mark.parametrize("min_voices", [True, 1, 2.5])
def test_polyphony_test_rejects_invalid_minimum(min_voices):
    with pytest.raises(ValueError, match="min_voices"):
        polyphony_test(make_midi(), min_voices=min_voices)


def test_major_block_chord_progression_passes_all_harmonic_checks():
    midi = make_timed_midi(
        block_chord_notes(
            [
                [60, 64, 67],  # C
                [55, 59, 62],  # G
                [57, 60, 64],  # Am
                [53, 57, 60],  # F
            ]
        )
    )

    results = run_harmonic_checks(midi, root="C", scale="major")

    assert results["scale"]["incorrect"] == 0
    assert results["chords"]["passed"] is True
    assert results["rhythm"]["passed"] is True
    assert results["positions"]["passed"] is True
    assert results["polyphony"]["passed"] is True


def test_minor_block_chord_progression_derives_diatonic_qualities():
    midi = make_timed_midi(
        block_chord_notes(
            [
                [57, 60, 64],  # Am
                [52, 55, 59],  # Em
                [53, 57, 60],  # F
                [50, 53, 57],  # Dm
            ]
        )
    )

    results = run_harmonic_checks(midi, root="A", scale="minor")

    assert results["scale"]["incorrect"] == 0
    assert results["chords"]["passed"] is True
    assert results["rhythm"]["passed"] is True
    assert results["positions"]["passed"] is True
    assert results["polyphony"]["passed"] is True


def test_chord_progression_reports_wrong_chord_by_bar():
    midi = make_timed_midi(
        block_chord_notes(
            [
                [60, 64, 67],
                [55, 59, 62],
                [50, 53, 57],  # Dm instead of Am
                [53, 57, 60],
            ]
        )
    )

    result = chord_progression_test(
        midi,
        root="C",
        scale="major",
        progression=PROGRESSION,
    )

    assert result["passed"] is False
    assert result["bars"][2] == {
        "bar": 3,
        "numeral": "vi",
        "onset_beat": 8.0,
        "expected_pitch_classes": [0, 4, 9],
        "actual_pitch_classes": [2, 5, 9],
        "missing_pitch_classes": [0, 4],
        "extra_pitch_classes": [2, 5],
        "passed": False,
    }


def test_harmonic_rhythm_rejects_midbar_onset():
    notes = block_chord_notes([[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]])
    notes.append((62, 2, 3))
    midi = make_timed_midi(notes)

    result = harmonic_rhythm_test(midi, expected_onsets=EXPECTED_ONSETS)

    assert result["passed"] is False
    assert result["unexpected_onsets"] == [2.0]


def test_chord_event_positions_rejects_short_note():
    notes = block_chord_notes([[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]])
    notes.remove((60, 0, 4))
    notes.append((60, 0, 3))
    midi = make_timed_midi(notes)

    result = chord_event_positions_test(
        midi,
        expected_starts=EXPECTED_ONSETS,
        expected_ends=EXPECTED_ENDS,
    )

    assert result["passed"] is False
    assert result["unexpected_positions"] == [{"start_beat": 0.0, "end_beat": 3.0}]


@pytest.mark.parametrize(
    ("root", "scale", "progression", "chords"),
    [
        (
            "C",
            "major",
            ["ii", "iii", "vii", "I"],
            [[62, 65, 69], [64, 67, 71], [59, 62, 65], [60, 64, 67]],  # Dm Em Bdim C
        ),
        (
            "A",
            "minor",
            ["i", "VI", "III", "VII"],
            [[57, 60, 64], [53, 57, 60], [60, 64, 67], [55, 59, 62]],  # Am F C G
        ),
    ],
)
def test_chord_progression_resolves_every_scale_degree(
    root, scale, progression, chords
):
    midi = make_timed_midi(block_chord_notes(chords))

    result = chord_progression_test(
        midi, root=root, scale=scale, progression=progression
    )

    assert result["passed"] is True


def test_chord_progression_rejects_unknown_numeral():
    midi = make_timed_midi(block_chord_notes([[60, 64, 67]]))

    with pytest.raises(ValueError, match="Unsupported Roman numeral 'VIII'"):
        chord_progression_test(midi, root="C", scale="major", progression=["VIII"])


SEVENTHS = [[62, 65, 69, 72], [55, 59, 62, 65], [60, 64, 67, 71], [57, 60, 64, 67]]


@pytest.mark.parametrize(
    ("root", "scale", "progression", "chords"),
    [
        ("C", "major", ["ii7", "V7", "Imaj7", "vi7"], SEVENTHS),  # Dm7 G7 Cmaj7 Am7
        ("A", "minor", ["iv7", "VII7", "IIImaj7", "i7"], SEVENTHS),
    ],
)
def test_chord_progression_reads_seventh_chords(root, scale, progression, chords):
    def run(chords):
        midi = make_timed_midi(block_chord_notes(chords))
        return chord_progression_test(midi, root, scale, progression)

    assert run(chords)["passed"] is True
    # A plain triad, then Dmaj7 in place of Dm7.
    for wrong in ([62, 65, 69], [62, 66, 69, 73]):
        bars = run([wrong, *chords[1:]])["bars"]
        assert [bar["passed"] for bar in bars] == [False, True, True, True]


@pytest.mark.parametrize(
    ("scale", "numeral", "hint"),
    [
        ("major", "I7", "use Imaj7"),
        ("major", "iimaj7", "use ii7"),
        ("minor", "ii7", "half-diminished"),
    ],
)
def test_chord_progression_rejects_sevenths_outside_the_scale(scale, numeral, hint):
    midi = make_timed_midi(block_chord_notes([[60, 64, 67, 70]]))

    with pytest.raises(ValueError, match=hint):
        chord_progression_test(midi, "C", scale, [numeral])


def test_chord_progression_strict_mode_rejects_extension():
    notes = block_chord_notes([[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]])
    notes.append((71, 0, 4))  # B extends C major to Cmaj7.
    midi = make_timed_midi(notes)

    result = chord_progression_test(
        midi,
        root="C",
        scale="major",
        progression=PROGRESSION,
    )

    assert result["passed"] is False
    assert result["bars"][0]["extra_pitch_classes"] == [11]


def rolled_chord_notes(chords, beats_per_chord=4):
    """Roll each chord up one sixteenth per tone; every tone ends at the span end."""
    return [
        (pitch, span * beats_per_chord + tone * 0.25, (span + 1) * beats_per_chord)
        for span, chord in enumerate(chords)
        for tone, pitch in enumerate(chord)
    ]


def test_rolled_chords_pass_span_checks_but_not_exact_onsets():
    midi = make_timed_midi(rolled_chord_notes(MAJOR_CHORDS))

    assert chord_spans_test(midi, **WHOLE_BAR_SPANS)["passed"] is True
    assert chord_release_test(midi, **WHOLE_BAR_SPANS)["passed"] is True
    assert chord_roll_test(midi, **WHOLE_BAR_SPANS)["passed"] is True
    assert (
        harmonic_rhythm_test(midi, expected_onsets=EXPECTED_ONSETS)["passed"] is False
    )


WRONG_BAR_3 = [[60, 64, 67], [55, 59, 62], [50, 53, 57], [53, 57, 60]]  # Dm for Am


def check_progression(notes):
    return chord_progression_test(
        make_timed_midi(notes), root="C", scale="major", progression=PROGRESSION
    )


@pytest.mark.parametrize(
    ("chords", "passed"), [(MAJOR_CHORDS, True), (WRONG_BAR_3, False)]
)
def test_chord_progression_reads_rolled_chords(chords, passed):
    result = check_progression(rolled_chord_notes(chords))

    assert result["passed"] is passed


@pytest.mark.parametrize(
    ("chords", "passed"), [(MAJOR_CHORDS, True), (WRONG_BAR_3, False)]
)
def test_chord_progression_ignores_melody_with_its_own_release(chords, passed):
    notes = block_chord_notes(chords)
    notes += [(74, 0, 1), (69, 4, 5), (71, 9, 10), (65, 13, 14)]  # off-chord tones

    result = check_progression(notes)

    assert result["passed"] is passed


# First-bar melodies over a C major chord (60, 64, 67), as Core writes them.
MELODIES = {
    "ends_with_chord": [(60, 0, 4), (64, 0, 4), (67, 0, 4), (74, 3, 4)],
    # The melody's 64 re-strikes the chord's, so the chord's ends at beat 1.
    "repeats_chord_tone": [(60, 0, 4), (64, 0, 1), (67, 0, 4), (64, 1, 2)],
    # The melody's 64 starts with the chord and replaces the chord's copy.
    "replaces_chord_tone": [(60, 0, 4), (64, 0, 1), (67, 0, 4), (74, 1, 2)],
}


@pytest.mark.parametrize("first_bar", MELODIES.values(), ids=MELODIES.keys())
def test_melody_over_a_chord_passes_chord_checks(first_bar):
    notes = first_bar + block_chord_notes(MAJOR_CHORDS)[3:]

    assert check_progression(notes)["passed"] is True
    assert chord_release_test(make_timed_midi(notes), **WHOLE_BAR_SPANS)["passed"]


@pytest.mark.parametrize(
    "first_bar",
    [
        [(60, 0, 4), (64, 0, 4), (67, 0, 4), (71, 0, 4)],  # Cmaj7
        [(60, 0, 4), (63, 0, 4), (67, 0, 4), (64, 1, 2)],  # Cm, E in the melody
        [(60, 0, 4), (67, 0, 4), (64, 3, 4)],  # no third until the melody
    ],
)
def test_chord_progression_rejects_wrong_chord_under_melody(first_bar):
    result = check_progression(first_bar + block_chord_notes(MAJOR_CHORDS)[3:])

    assert [bar["bar"] for bar in result["bars"] if not bar["passed"]] == [1]


@pytest.mark.parametrize(
    "first_bar",
    [
        [(60, 0, 2), (64, 0, 2), (67, 0, 2), (74, 2, 4)],  # short chord
        [(pitch, beat, beat + 1) for beat in range(4) for pitch in (60, 64, 67)],
        [(60, 0, 1), (64, 1, 2), (67, 2, 4)],  # arpeggio, no chord to hold
    ],
    ids=["short_under_melody", "restruck", "arpeggio"],
)
def test_chord_release_still_rejects_chords_not_held(first_bar):
    notes = first_bar + block_chord_notes(MAJOR_CHORDS)[3:]

    result = chord_release_test(make_timed_midi(notes), **WHOLE_BAR_SPANS)

    assert [span["span"] for span in result["spans"] if not span["passed"]] == [1]


def test_chord_progression_leaves_chord_length_to_chord_release():
    notes = [
        (pitch, bar * 4, bar * 4 + 1)
        for bar, chord in enumerate(MAJOR_CHORDS)
        for pitch in chord
    ]
    midi = make_timed_midi(notes)

    assert check_progression(notes)["passed"] is True
    assert chord_release_test(midi, **WHOLE_BAR_SPANS)["passed"] is False


def test_chord_spans_ignores_notes_held_from_earlier_span():
    # C major rings through both spans; only D starts in the second span.
    notes = [(60, 0, 8), (64, 0, 8), (67, 0, 8), (62, 4, 8)]
    midi = make_timed_midi(notes)

    result = chord_spans_test(midi, beats_per_chord=4, chord_count=2)

    assert result["passed"] is False
    assert [span["max_voices"] for span in result["spans"]] == [3, 1]


def test_chord_spans_fails_empty_half_bar_spans():
    midi = make_timed_midi(block_chord_notes(MAJOR_CHORDS))

    result = chord_spans_test(midi, beats_per_chord=2, chord_count=8)

    assert result["passed"] is False
    assert [s["span"] for s in result["spans"] if not s["passed"]] == [2, 4, 6, 8]


def test_chord_release_reports_second_chord_inside_span():
    notes = block_chord_notes(MAJOR_CHORDS)
    first_bar = [note for note in notes if note[1] == 0]
    for note in first_bar:
        notes.remove(note)
    notes += [(60, 0, 2), (64, 0, 2), (67, 0, 2), (65, 2, 4), (69, 2, 4), (72, 2, 4)]
    midi = make_timed_midi(notes)

    spans = chord_spans_test(midi, **WHOLE_BAR_SPANS)
    release = chord_release_test(midi, **WHOLE_BAR_SPANS)

    assert spans["passed"] is True
    assert release["passed"] is False
    assert release["spans"][0]["wrong_end_beats"] == [2.0]
    assert release["incorrect"] == 3


def test_chord_release_rejects_tones_ringing_into_next_span():
    notes = [
        (pitch, start, start + 4)
        for pitch, start, _ in rolled_chord_notes(MAJOR_CHORDS)
    ]
    midi = make_timed_midi(notes)

    result = chord_release_test(midi, **WHOLE_BAR_SPANS)

    assert result["passed"] is False
    assert result["spans"][0]["wrong_end_beats"] == [4.25, 4.5]


def test_chord_roll_fails_block_chords():
    midi = make_timed_midi(block_chord_notes(MAJOR_CHORDS))

    result = chord_roll_test(midi, **WHOLE_BAR_SPANS)

    assert result["passed"] is False
    assert [span["entry_beats"] for span in result["spans"]] == [
        [0.0],
        [4.0],
        [8.0],
        [12.0],
    ]


@pytest.mark.parametrize(
    ("chord_notes", "passed"),
    [(block_chord_notes, False), (rolled_chord_notes, True)],
    ids=["block", "rolled"],
)
def test_chord_roll_grades_the_chord_under_a_melody(chord_notes, passed):
    melody = [
        (pitch, bar * 4 + beat, bar * 4 + beat + 1)
        for bar in range(4)
        for beat, pitch in enumerate((72, 74, 76, 77))
    ]
    midi = make_timed_midi(chord_notes(MAJOR_CHORDS) + melody)

    assert chord_roll_test(midi, **WHOLE_BAR_SPANS)["passed"] is passed


def test_span_checks_fail_notes_after_last_span():
    notes = [*rolled_chord_notes(MAJOR_CHORDS), (60, 16, 17)]
    midi = make_timed_midi(notes)

    for check in (chord_spans_test, chord_release_test, chord_roll_test):
        result = check(midi, **WHOLE_BAR_SPANS)
        assert result["passed"] is False
        assert result["outside_notes"] == 1


@pytest.mark.parametrize(
    "params",
    [
        {"beats_per_chord": 0, "chord_count": 4},
        {"beats_per_chord": 4, "chord_count": 0},
        {"beats_per_chord": 4, "chord_count": True},
        {"beats_per_chord": 4, "chord_count": 1.5},
    ],
)
def test_span_checks_reject_invalid_spans(params):
    for check in (chord_spans_test, chord_release_test, chord_roll_test):
        with pytest.raises(ValueError, match=r"beats_per_chord|chord_count"):
            check(make_midi(), **params)


def test_chord_spans_rejects_invalid_minimum():
    with pytest.raises(ValueError, match="min_voices"):
        chord_spans_test(make_midi(), **WHOLE_BAR_SPANS, min_voices=1)
