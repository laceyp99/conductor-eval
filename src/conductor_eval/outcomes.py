"""Shared evaluation outcomes."""


def get_overall_status(result: dict) -> str:
    """Keep rate limits distinct from other generation errors."""
    tests = result["tests"]
    if result.get("error") and "overall_status" not in tests:
        return "generation_error"
    return tests["overall_status"]
