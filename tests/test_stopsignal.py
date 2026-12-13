"""CLI-level opt-in stop signal: handler only sets a flag, respects other handlers."""

import os
import signal

import pytest

from pathgennie.core.stopsignal import (
    StopSignal, resolve_signal, run_with_stop_signal, stop_on_signal,
)

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")


@pytest.fixture(autouse=True)
def _restore():
    old = signal.getsignal(signal.SIGUSR1)
    yield
    signal.signal(signal.SIGUSR1, old)


def test_resolve_signal():
    assert resolve_signal(None) is None and resolve_signal("") is None
    assert resolve_signal("TERM") == resolve_signal("sigterm") == int(signal.SIGTERM)
    assert resolve_signal("usr1") == int(signal.SIGUSR1)
    for bad in ("NOPE", "KILL"):
        with pytest.raises(ValueError):
            resolve_signal(bad)


def test_handler_sets_flag_ignores_repeats_and_restores():
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    state = StopSignal()
    with stop_on_signal("USR1", state):
        assert signal.getsignal(signal.SIGUSR1) is not signal.SIG_DFL
        os.kill(os.getpid(), signal.SIGUSR1)
        assert state.event.is_set() and state.received == int(signal.SIGUSR1)
        os.kill(os.getpid(), signal.SIGUSR1)       # second signal: no exception, still one stop
        assert state.received == int(signal.SIGUSR1)
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    state.exit_if_signalled()                      # signal arrived but run not cut short: no exit
    state.stopped_early = True
    with pytest.raises(SystemExit) as exc:
        state.exit_if_signalled()
    assert exc.value.code == 128 + int(signal.SIGUSR1)


def test_default_is_no_handler():
    state = StopSignal()
    with stop_on_signal(None, state):
        assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    state.exit_if_signalled()      # nothing received: no exit


def test_existing_python_handler_is_left_alone(capsys):
    def mine(signum, frame):
        pass

    signal.signal(signal.SIGUSR1, mine)
    state = StopSignal()
    with stop_on_signal("USR1", state):
        assert signal.getsignal(signal.SIGUSR1) is mine
        os.kill(os.getpid(), signal.SIGUSR1)
        assert not state.event.is_set()
    assert signal.getsignal(signal.SIGUSR1) is mine
    assert "not installed" in capsys.readouterr().out


def test_ignored_signal_is_left_alone():
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    with stop_on_signal("USR1", StopSignal()):
        assert signal.getsignal(signal.SIGUSR1) is signal.SIG_IGN
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_IGN


def test_non_python_handler_none_is_never_installed_or_restored(monkeypatch):
    calls = []
    monkeypatch.setattr(signal, "getsignal", lambda s: None)
    monkeypatch.setattr(signal, "signal", lambda *a: calls.append(a))
    with stop_on_signal("USR1", StopSignal()):
        pass
    assert calls == []        # no signal.signal(sig, None) -> no TypeError


def test_run_with_stop_signal_exits_with_conventional_status():
    def impl(stop, stack):
        stack.enter_context(stop_on_signal("USR1", stop))
        os.kill(os.getpid(), signal.SIGUSR1)
        assert stop.event.is_set()
        os.kill(os.getpid(), signal.SIGUSR1)      # during "finalising": ignored
        stop.stopped_early = True                 # what the CLI copies from the driver
        return "written"

    with pytest.raises(SystemExit) as exc:
        run_with_stop_signal(lambda stop, stack: impl(stop, stack))
    assert exc.value.code == 128 + int(signal.SIGUSR1)
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL


def test_handler_not_installed_off_the_main_thread(capsys):
    import threading

    out = {}

    def target():
        with stop_on_signal("USR1", StopSignal()):
            out["h"] = signal.getsignal(signal.SIGUSR1)

    t = threading.Thread(target=target)
    t.start()
    t.join()
    assert out["h"] is signal.SIG_DFL


def test_signal_that_did_not_cut_the_run_short_exits_zero():
    def impl(stop, stack):
        stack.enter_context(stop_on_signal("USR1", stop))
        os.kill(os.getpid(), signal.SIGUSR1)      # lands in the last cycle
        assert stop.received is not None and not stop.cut_short
        return "completed"                        # stopped_early stays False

    assert run_with_stop_signal(lambda stop, stack: impl(stop, stack)) == "completed"


def test_handler_message_does_not_use_print(capfd, monkeypatch):
    import builtins
    def boom(*a, **k):
        raise AssertionError("print called from signal handler")
    state = StopSignal()
    with stop_on_signal("USR1", state):
        monkeypatch.setattr(builtins, "print", boom)
        os.kill(os.getpid(), signal.SIGUSR1)
        monkeypatch.undo()
    assert state.received == int(signal.SIGUSR1)
    assert "Signal" in capfd.readouterr().err
