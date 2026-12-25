"""Decode the next pieces of video on a second thread while the card works.

`read_ahead` hands out one span of frames after the other, in the order asked, each read by the
same `read(first, last)` call a plain loop would make, one at a time on one thread; so the frames
are the same and only the waiting goes.  The TAPNext bridges use it (ball17._bridge).

Memory: the frames queued plus the span being read never pass `budget` frames, or one span when
that alone is longer; the caller also holds the span it is working on, as before.  At 1920 x 1080
a frame is 6.2 MB, so the default 64 frames are 0.4 GB.
"""

import threading
from collections import deque

FRAMES = 64  # frames decoded ahead of the span in use


def read_ahead(spans, read, budget=FRAMES, on=True):
    """Yield read(first, last) for each (first, last) of spans, in order.

    on=False reads on the caller's thread, one span when asked for it.  An error in `read` comes
    out here as a RuntimeError naming the span, after the spans read before it.  Close the
    generator (contextlib.closing) when leaving early: that stops the reader and waits for it.
    """
    if not on:
        for first, last in spans:
            yield read(first, last)
        return
    cv = threading.Condition()
    ready = deque()  # (frames, length), read and not yet handed out
    held = 0  # frames in `ready`
    stop = False
    error = None  # (first, last, exception)

    def reader():
        nonlocal held, error
        first = last = None
        try:
            for first, last in spans:
                n = last - first + 1
                with cv:
                    while ready and held + n > budget and not stop:
                        cv.wait()
                    if stop:
                        return
                out = read(first, last)
                with cv:
                    ready.append((out, n))
                    held += n
                    cv.notify_all()
                del out
        except BaseException as e:  # handed to the caller's thread
            with cv:
                error = (first, last, e)
                cv.notify_all()

    thread = threading.Thread(target=reader, name='read-ahead', daemon=True)
    thread.start()
    try:
        for _ in spans:
            with cv:
                while not ready and error is None and thread.is_alive():
                    cv.wait(0.5)
                if not ready:
                    if error is None:
                        raise RuntimeError('the frame reader stopped before the end')
                    first, last, e = error
                    raise RuntimeError(
                        'reading frames %s..%s failed: %s: %s' % (first, last, type(e).__name__, e)
                    ) from e
                out, n = ready.popleft()
                held -= n
                cv.notify_all()
            yield out
            del out
    finally:
        with cv:
            stop = True
            cv.notify_all()
        thread.join()
