"""Opt-in conversion of a scheduler signal into a clean, cycle-boundary stop.

The driver itself never touches signal handlers; it only checks a
``threading.Event`` between cycles (see ``PathGennieDriver.request_stop``). The
``pg_*`` command-line entry points use :func:`stop_on_signal` to set that event
from a signal, if the user asked for it with ``pathgennie.stop_signal``.
"""

from __future__ import annotations

import os
import signal
import threading
from contextlib import contextmanager
from typing import Iterator, Optional


def resolve_signal(name) -> Optional[int]:
    """``"TERM"``/``"SIGTERM"``/``"usr1"`` -> signal number; ``None``/``""`` -> None."""
    if name in (None, "", False):
        return None
    text = str(name).strip().upper()
    if not text.startswith("SIG"):
        text = "SIG" + text
    sig = getattr(signal, text, None)
    if not isinstance(sig, signal.Signals):
        raise ValueError(f"pathgennie.stop_signal: unknown signal {name!r}")
    if sig in (signal.SIGKILL, signal.SIGSTOP):
        raise ValueError(f"pathgennie.stop_signal: {text} cannot be caught")
    return int(sig)


class StopSignal:
    """State shared between the handler and the CLI: the stop event and what fired."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.received: Optional[int] = None
        # Set by the CLI from ``driver.stopped_early`` once the run has returned: True
        # only if the run was actually cut short by the stop request.
        self.stopped_early = False

    @property
    def cut_short(self) -> bool:
        """A signal arrived *and* the run really ended early because of it.

        A signal that lands during the last (or converging) cycle finds nothing left
        to stop: the run completes normally, so the downstream stage still runs and
        the exit status is 0."""
        return self.received is not None and self.stopped_early

    def exit_if_signalled(self) -> None:
        """Exit with the conventional ``128 + signum`` status if a signal cut the run short.

        Call after the run's outputs are written."""
        if self.cut_short:
            raise SystemExit(128 + self.received)


@contextmanager
def stop_on_signal(name, state: StopSignal) -> Iterator[StopSignal]:
    """Install a handler that only sets ``state.event`` (and records the signal).

    * ``name`` of ``None`` installs nothing.
    * Only in the main thread, and only if the signal currently has the default
      disposition: a Python handler, ``SIG_IGN`` or a non-Python handler
      (``signal.getsignal`` returns ``None``) belongs to someone else and is left
      alone, with a warning.
    * A repeated signal is ignored (the handler returns at once without touching the
      event): the run is already finishing its cycle and writing its final state.
    * On exit the previous handler is restored, never ``signal.signal(sig, None)``.
    """
    sig = resolve_signal(name)
    installed = False
    previous = None
    if sig is not None:
        if threading.current_thread() is not threading.main_thread():
            print("Warning: stop_signal ignored (not running in the main thread)")
        else:
            previous = signal.getsignal(sig)
            if previous is not signal.SIG_DFL:
                print(f"Warning: stop_signal {name!r} not installed: the signal already has a "
                      "handler (or is ignored / handled outside Python)")
            else:
                def _handler(signum, frame):
                    if state.received is not None:
                        # Already stopping. Return at once: a second Event.set() could
                        # interrupt the first inside its (non-reentrant) lock and deadlock.
                        return
                    state.received = signum
                    # No print() here: it is not reentrant, and the handler can
                    # interrupt a print already in progress. os.write is safe.
                    try:
                        os.write(2, (f"Signal {signum} received: finishing the current cycle, "
                                     "then writing the final state\n").encode())
                    except OSError:  # pragma: no cover - stderr closed
                        pass
                    state.event.set()

                try:
                    signal.signal(sig, _handler)
                    installed = True
                except (ValueError, OSError) as exc:  # pragma: no cover - restricted environments
                    print(f"Warning: could not install stop_signal handler: {exc}")
    try:
        yield state
    finally:
        if installed:
            signal.signal(sig, previous)  # previous is SIG_DFL here, never None




def run_with_stop_signal(impl, *args):
    """Call ``impl(*args, stop=StopSignal, stack=ExitStack)`` and exit with
    ``128 + signum`` afterwards if a stop signal cut the run short (``impl`` sets
    ``stop.stopped_early`` from ``driver.stopped_early``).

    ``impl`` enters ``stop_on_signal(pg_cfg.get("stop_signal"), stop)`` on ``stack``
    once its config is known, so the handler stays installed (a repeated signal is
    ignored) until ``impl`` has written its final outputs."""
    from contextlib import ExitStack

    stop = StopSignal()
    with ExitStack() as stack:
        result = impl(*args, stop=stop, stack=stack)
    stop.exit_if_signalled()
    return result
