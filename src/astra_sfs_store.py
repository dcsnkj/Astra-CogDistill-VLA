"""c10d rendezvous Store backed by atomic files on the shared 30T SFS.

Why this exists (measured on these two notebooks, 2026-11-17):
  * host TCP between the two instances is blocked, so the default TCPStore
    rendezvous that torchrun uses cannot complete across hosts;
  * the NPU network (29.83.x.x) IS reachable (hccn_tool ping ~0.078 ms), so real
    collectives work over HCCL once a static RANK_TABLE_FILE names every device.

This Store therefore carries ONLY rank-addressing keys for CPU rendezvous.
Gradients never travel over SFS; they go over the NPU HCCL transport.
"""
from contextlib import contextmanager
import datetime
import hashlib
import os
from pathlib import Path
import time
import uuid

import torch.distributed as dist


class SFSStore(dist.Store):
    """File-per-key c10d Store; every write is atomic via tmpfile + rename."""

    def __init__(self, folder, timeout=datetime.timedelta(seconds=600)):
        super().__init__()
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.set_timeout(timeout)

    def set_timeout(self, timeout):
        super().set_timeout(timeout)
        self.seconds = timeout.total_seconds()

    def _path(self, key):
        return self.folder / (hashlib.sha256(str(key).encode()).hexdigest() + ".value")

    @staticmethod
    def _bytes(value):
        return value.encode() if isinstance(value, str) else bytes(value)

    def set(self, key, value):
        path = self._path(key)
        tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
        try:
            with tmp.open("xb") as f:
                f.write(self._bytes(value))
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def get(self, key):
        self.wait([key])
        return self._path(key).read_bytes()

    def check(self, keys):
        return all(self._path(key).is_file() for key in keys)

    def wait(self, keys, timeout=None):
        seconds = self.seconds if timeout is None else timeout.total_seconds()
        deadline = time.monotonic() + seconds
        while not self.check(keys):
            if time.monotonic() > deadline:
                raise TimeoutError(f"SFS rendezvous keys missing: {keys}")
            time.sleep(0.02)

    @contextmanager
    def _lock(self, key):
        lock = self._path(key).with_suffix(".lock")
        deadline = time.monotonic() + self.seconds
        while True:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                if time.monotonic() > deadline:
                    raise TimeoutError("SFS atomic-key owner did not release lock")
                time.sleep(0.01)
        try:
            yield
        finally:
            lock.rmdir()

    def add(self, key, value):
        with self._lock(key):
            path = self._path(key)
            number = int(path.read_bytes()) if path.exists() else 0
            number += value
            self.set(key, str(number))
            return number

    def compare_set(self, key, expected, desired):
        with self._lock(key):
            path = self._path(key)
            actual = path.read_bytes() if path.exists() else b""
            if actual == self._bytes(expected):
                actual = self._bytes(desired)
                self.set(key, actual)
            return actual

    def getNumKeys(self):
        return len(list(self.folder.glob("*.value")))

    def num_keys(self):
        return self.getNumKeys()

    def deleteKey(self, key):
        path = self._path(key)
        with self._lock(key):
            if not path.exists():
                return False
            path.unlink()
            return True

    def delete_key(self, key):
        return self.deleteKey(key)

    def append(self, key, value):
        with self._lock(key):
            path = self._path(key)
            actual = path.read_bytes() if path.exists() else b""
            self.set(key, actual + self._bytes(value))

    def multi_get(self, keys):
        return [self.get(key) for key in keys]

    def multi_set(self, keys, values):
        if len(keys) != len(values):
            raise ValueError("Mismatched store vectors")
        for key, value in zip(keys, values):
            self.set(key, value)

    def has_extended_api(self):
        return True
