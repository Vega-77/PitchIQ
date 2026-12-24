"""Process pools that end with an error when a worker dies, instead of waiting for ever.

A multiprocessing.Pool replaces a dead worker and goes on waiting for the task it held, and
starts a worker that cannot start again and again: an unattended run would never end. These
are concurrent.futures pools, which break at either.
"""

import contextlib
import multiprocessing as mp
import os
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import psutil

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


def _leave_when_gone(pid):
    try:
        psutil.Process(pid).wait()
    except psutil.NoSuchProcess:
        pass
    os._exit(1)


def leave_when_gone(pid):
    """End this program as soon as process `pid` is gone: for one started with subprocess,
    which has no multiprocessing parent. `pid` None or empty: nothing to watch."""
    if pid:
        threading.Thread(target=_leave_when_gone, args=(int(pid),), daemon=True).start()


def _start(initializer, initargs):
    leave_with_parent()
    if initializer:
        initializer(*initargs)


def new(procs, initializer=None, initargs=(), context=None):
    """A pool of `procs` processes, which start as tasks are submitted; close it with end()."""
    return ProcessPoolExecutor(
        procs,
        mp_context=context and mp.get_context(context),
        initializer=_start,
        initargs=(initializer, initargs),
    )


def end(pool):
    """Stop `pool`'s processes, busy or not (as leaving a `with Pool()` did)."""
    for p in list((getattr(pool, '_processes', None) or {}).values()):
        p.terminate()
    pool.shutdown(wait=True, cancel_futures=True)


def _stopped():
    return SystemExit('STOPPED: %s; the next try redoes this step' % DIED)


@contextlib.contextmanager
def _or_stop_starting():
    """As _or_stop, around making a pool and submitting to it, where an error of any of these
    kinds means a worker could not start (no memory or commit left for a process or thread)."""
    try:
        yield
    except (OSError, MemoryError, RuntimeError) as e:  # BrokenProcessPool is a RuntimeError
        traceback.print_exc()  # a SystemExit prints no cause, and the log should say why
        raise _stopped() from e


@contextlib.contextmanager
def _or_stop():
    try:
        yield
    except BrokenProcessPool:
        raise _stopped() from None


@contextlib.contextmanager
def _environ(env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Pool:
    """`with multiprocessing.Pool(...) as pool` for a step's own program: the same `map`,
    `imap` and `imap_unordered`, one task at a time to a worker, and a lost worker ends the
    program with one line. `context`: a start method; `env`: set for the workers only."""

    def __init__(self, procs, initializer=None, initargs=(), context=None, env=None):
        with _or_stop_starting():
            self._pool = new(procs, initializer, initargs, context)
        self._env = env or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        end(self._pool)

    def _submit(self, fn, items):
        items = list(items)  # an error in making them is not a worker's
        with _or_stop_starting(), _environ(self._env):  # a submit is what starts a worker
            return [self._pool.submit(fn, x) for x in items]

    def imap(self, fn, items):
        """Results in the items' order, each as soon as it and those before it are done."""
        tasks = self._submit(fn, items)

        def results():
            tasks.reverse()
            while tasks:
                with _or_stop():
                    got = tasks.pop().result()  # popped: a result is not kept here
                yield got

        return results()

    def imap_unordered(self, fn, items):
        """Results as they are done."""
        tasks = as_completed(self._submit(fn, items))

        def results():
            for task in tasks:
                with _or_stop():
                    got = task.result()
                yield got

        return results()

    def map(self, fn, items, chunksize=1):
        """All the results in order. `chunksize` is taken as Pool.map's and has no effect."""
        return list(self.imap(fn, items))


def pmap(fn, items, procs):
    """Pool(procs).map(fn, items), ending this program with one line if a worker is lost."""
    with Pool(procs) as pool:
        return pool.map(fn, items)
