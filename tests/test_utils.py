import pytest

from dep_tools import utils


def test_retry_succeeds_after_transient_errors(monkeypatch):
    sleeps = []
    monkeypatch.setattr(utils.time, "sleep", sleeps.append)

    attempts = 0

    @utils._retry(tries=4, delay=0.5)
    def flaky(value):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient")
        return value

    assert flaky("ok") == "ok"
    assert attempts == 3
    assert sleeps == [0.5, 0.5]


def test_retry_reraises_after_exhausting_tries(monkeypatch):
    sleeps = []
    monkeypatch.setattr(utils.time, "sleep", sleeps.append)

    attempts = 0

    @utils._retry(tries=3, delay=1.0)
    def always_fails():
        nonlocal attempts
        attempts += 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        always_fails()

    assert attempts == 3
    assert sleeps == [1.0, 1.0]
