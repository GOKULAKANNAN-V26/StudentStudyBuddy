import errno
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

_lock_registry: dict[str, threading.RLock] = {}
_lock_registry_guard = threading.Lock()
_thread_state = threading.local()


def _thread_lock(key: str) -> threading.RLock:
    with _lock_registry_guard:
        lock = _lock_registry.get(key)
        if lock is None:
            lock = threading.RLock()
            _lock_registry[key] = lock
        return lock


def _acquire_file_lock(handle) -> None:
    if sys.platform.startswith("win"):
        import msvcrt

        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:
                if error.errno not in {
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EDEADLK,
                } and getattr(error, "winerror", None) not in {33, 36}:
                    raise
                time.sleep(0.05)

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _release_file_lock(handle) -> None:
    if sys.platform.startswith("win"):
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def vector_index_lock(index_path: Path) -> Generator[None, None, None]:
    """Serialize index operations across local threads and processes."""
    lock_path = index_path.with_name(f".{index_path.name}.lock")
    key = str(lock_path.resolve())
    local_lock = _thread_lock(key)
    local_lock.acquire()
    held = getattr(_thread_state, "held", None)
    if held is None:
        held = {}
        _thread_state.held = held

    try:
        if key in held:
            held[key] += 1
            try:
                yield
            finally:
                held[key] -= 1
            return

        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as handle:
            _acquire_file_lock(handle)
            held[key] = 1
            try:
                yield
            finally:
                held.pop(key, None)
                _release_file_lock(handle)
    finally:
        local_lock.release()
