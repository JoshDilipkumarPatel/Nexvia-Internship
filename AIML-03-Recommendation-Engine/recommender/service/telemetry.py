from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

import anyio


class AsyncTelemetryBuffer:
    """Thread-safe in-memory telemetry buffer with non-blocking enqueue and batched JSONL flush."""

    def __init__(self, batch_size: int = 256, max_buffer_size: int = 100_000) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_buffer_size < 1:
            raise ValueError("max_buffer_size must be >= 1")

        self.batch_size = batch_size
        self.max_buffer_size = max_buffer_size
        self._queues: dict[Path, deque[dict[str, Any]]] = {}
        self._queue_lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._ensured_dirs: set[Path] = set()
        self._enqueued_count = 0
        self._flushed_count = 0
        self._dropped_count = 0

    @staticmethod
    def _normalize_path(file_path: Path | str) -> Path:
        return file_path if isinstance(file_path, Path) else Path(file_path)

    def enqueue(self, file_path: Path | str, record: dict[str, Any]) -> None:
        """Appends a telemetry record to the per-path in-memory deque with zero disk I/O."""
        target = self._normalize_path(file_path)
        with self._queue_lock:
            queue = self._queues.get(target)
            if queue is None:
                queue = deque()
                self._queues[target] = queue
            if len(queue) >= self.max_buffer_size:
                queue.popleft()
                self._dropped_count += 1
            queue.append(record)
            self._enqueued_count += 1

    def flush(self, file_path: Path | str | None = None) -> int:
        """Flushes queued records for a specific file or all files to JSONL in batched chunks."""
        target = self._normalize_path(file_path) if file_path is not None else None
        with self._flush_lock:
            batches: list[tuple[Path, list[dict[str, Any]]]] = []
            with self._queue_lock:
                if target is not None:
                    queue = self._queues.pop(target, None)
                    if queue:
                        batches.append((target, list(queue)))
                else:
                    for path, queue in self._queues.items():
                        if queue:
                            batches.append((path, list(queue)))
                    self._queues.clear()

            if not batches:
                return 0

            total_flushed = 0
            for dest_path, records in batches:
                parent_dir = dest_path.parent
                if parent_dir not in self._ensured_dirs:
                    parent_dir.mkdir(parents=True, exist_ok=True)
                    self._ensured_dirs.add(parent_dir)
                try:
                    stream = dest_path.open("a", encoding="utf-8")
                except FileNotFoundError:
                    parent_dir.mkdir(parents=True, exist_ok=True)
                    self._ensured_dirs.add(parent_dir)
                    stream = dest_path.open("a", encoding="utf-8")
                with stream:
                    if len(records) == 1:
                        stream.write(json.dumps(records[0]) + "\n")
                    else:
                        for start in range(0, len(records), self.batch_size):
                            chunk = records[start : start + self.batch_size]
                            stream.write("".join(json.dumps(rec) + "\n" for rec in chunk))
                total_flushed += len(records)

            with self._queue_lock:
                self._flushed_count += total_flushed
            return total_flushed

    def write_record(self, file_path: Path | str, record: dict[str, Any]) -> None:
        """Convenience helper that enqueues a record and immediately flushes its target file."""
        self.enqueue(file_path, record)
        self.flush(file_path)

    async def aflush(self, file_path: Path | str | None = None) -> int:
        """Asynchronously flushes queued records, offloading large batches to a worker thread."""
        if self.pending_count(file_path) > self.batch_size:
            return await anyio.to_thread.run_sync(self.flush, file_path)
        return self.flush(file_path)

    def pending_count(self, file_path: Path | str | None = None) -> int:
        """Returns the number of buffered records waiting to be flushed."""
        with self._queue_lock:
            if file_path is not None:
                target = self._normalize_path(file_path)
                queue = self._queues.get(target)
                return len(queue) if queue is not None else 0
            return sum(len(queue) for queue in self._queues.values())

    def stats(self) -> dict[str, int]:
        """Returns aggregate telemetry counters."""
        with self._queue_lock:
            pending = sum(len(queue) for queue in self._queues.values())
            return {
                "enqueued": self._enqueued_count,
                "flushed": self._flushed_count,
                "dropped": self._dropped_count,
                "pending": pending,
            }

    def clear(self) -> None:
        """Clears all queued records and resets telemetry counters."""
        with self._flush_lock:
            with self._queue_lock:
                self._queues.clear()
                self._enqueued_count = 0
                self._flushed_count = 0
                self._dropped_count = 0
            self._ensured_dirs.clear()


telemetry_buffer = AsyncTelemetryBuffer()
