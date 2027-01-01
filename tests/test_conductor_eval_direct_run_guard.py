from conductor_eval import (
    DIRECT_EVALUATION_CONFIRMATION,
    confirm_direct_evaluation,
)


def test_direct_evaluation_confirmation_requires_exact_phrase():
    assert confirm_direct_evaluation(lambda _prompt: "y") is False
    assert (
        confirm_direct_evaluation(lambda _prompt: DIRECT_EVALUATION_CONFIRMATION)
        is True
    )


def test_direct_evaluation_confirmation_handles_closed_stdin():
    def raise_eof(_prompt):
        raise EOFError

    assert confirm_direct_evaluation(raise_eof) is False
