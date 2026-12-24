"""Process pools that end with an error when a worker dies, instead of waiting for ever.

A multiprocessing.Pool replaces a dead worker and goes on waiting for the task it held, and
starts a worker that cannot start again and again: an unattended run would never end. These
are concurrent.futures pools, which break at either.
"""

import multiprocessing as mp
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

DIED = 'a worker process died or could not start'


class WorkerDied(RuntimeError):
    """A process a step was waiting on is gone."""


def _leave_with_parent():
    mp.parent_process().join()
    os._exit(1)  # nothing is left to hand a result to


def leave_with_parent():
    """End this multiprocessing child as soon as its parent is gone."""
    if mp.parent_process() is not None:
        threading.Thread(target=_leave_with_parent, daemon=True).start()


def _start(initializer, initargs):
    leave_with_parent()
    if initializer:
        initializer(*initargs)


def new(procs, initializer=None, initargs=()):
    """A pool of `procs` processes, which start as tasks are submitted; close it with end()."""
    return ProcessPoolExecutor(procs, initializer=_start, initargs=(initializer, initargs))


def end(pool):
    """Stop `pool`'s processes, busy or not (as leaving a `with Pool()` did)."""
    for p in list((getattr(pool, '_processes', None) or {}).values()):
        p.terminate()
    pool.shutdown(wait=True, cancel_futures=True)


def pmap(fn, items, procs):
    """Pool(procs).map(fn, items), ending this program with one line if a worker is lost."""
    pool = new(procs)
    try:
        return list(pool.map(fn, items))
    except BrokenProcessPool:
        raise SystemExit('STOPPED: %s; the next try redoes this step' % DIED) from None
    finally:
        end(pool)
