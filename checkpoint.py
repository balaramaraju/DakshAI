"""Local checkpoint history and explicit single-file checkpoint helpers."""
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import warnings

import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CheckpointManager:
    """Single writer. Publish complete directories by same-volume rename."""

    def __init__(self, root):
        self.root = Path(root)

    def entries(self):
        return sorted((path for path in self.root.glob("checkpoint-*-step-*")
                       if not path.is_symlink() and (path / "COMPLETE").is_file()),
                      reverse=True)

    @staticmethod
    def verify(folder):
        meta = json.loads((folder / "COMPLETE").read_text(encoding="utf8"))
        path = folder / "state.ckpt"
        if meta["sha256"] != digest(path):
            raise ValueError(f"Checksum mismatch in {path}")
        return path

    def latest(self):
        entries = self.entries()
        for folder in entries:
            try:
                return self.verify(folder)
            except (OSError, ValueError, KeyError, TypeError) as error:
                warnings.warn(f"Skipping invalid checkpoint {folder}: {error}")
        if entries:
            raise ValueError("No valid checkpoint remains. Use --fresh to start over.")
        return None

    def save(self, model, optimizer, scheduler, step, settings, progress=None, scaler=None,
             timing=None):
        started = time.perf_counter()
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        folder = self.root / f"checkpoint-{stamp}-step-{step:09d}"
        tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".pending-"))
        try:
            path = tmp / "state.ckpt"
            save_checkpoint(path, None, model, optimizer, scheduler, step, settings,
                            announce=False, progress=progress, scaler=scaler, timing=timing)
            before_hash = time.perf_counter()
            meta = dict(step=step, utc=stamp, sha256=digest(path))
            if timing is not None:
                timing.update(checksum_s=time.perf_counter() - before_hash,
                              checkpoint_bytes=path.stat().st_size)
            self._publish(tmp, folder, meta, progress)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        self._rotate(folder, step)
        if timing is not None:
            timing["checkpoint_s"] = time.perf_counter() - started

    @staticmethod
    def _publish(tmp, folder, meta, progress):
        if progress:
            (tmp / "dataset_state.json").write_text(json.dumps(progress, indent=2), encoding="utf8")
        (tmp / "COMPLETE").write_text(json.dumps(meta), encoding="utf8")
        tmp.rename(folder)

    def _rotate(self, folder, step):
        print(f"Saved step {step} to {folder / 'state.ckpt'}", flush=True)
        for old in self.entries()[3:]:
            if old == folder or {p.name for p in old.iterdir()} - {"state.ckpt", "COMPLETE", "dataset_state.json"}:
                continue
            (old / "COMPLETE").unlink()
            (old / "state.ckpt").unlink(missing_ok=True)
            (old / "dataset_state.json").unlink(missing_ok=True)
            old.rmdir()


class AsyncCheckpoints:
    """One immutable local snapshot at a time. Only the main thread touches tensors."""

    def __init__(self, manager, staging):
        self.manager = manager
        self.staging = Path(staging)
        self.pending = None

    def __enter__(self):
        self.staging.mkdir(parents=True, exist_ok=True)
        if self.staging.resolve() == self.manager.root.resolve():
            raise ValueError("Use a separate local checkpoint staging directory")
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-copy")
        return self

    def __exit__(self, *exc):
        try:
            self.wait()
        finally:
            self.pool.shutdown(wait=True)

    def wait(self):
        if self.pending is not None:
            future, self.pending = self.pending, None
            return future.result()

    def poll(self):
        if self.pending is not None and self.pending.done():
            return self.wait()

    def save(self, model, optimizer, scheduler, step, settings, progress, scaler=None):
        # Never queue a second large file behind a slow volume.
        started = time.perf_counter()
        previous = self.wait()
        ready = time.perf_counter()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        local = Path(tempfile.mkdtemp(prefix=f"step-{step}-", dir=self.staging))
        path = local / "state.ckpt"
        try:
            save_checkpoint(path, None, model, optimizer, scheduler, step, settings,
                            announce=False, progress=progress, scaler=scaler)
        except BaseException:
            shutil.rmtree(local, ignore_errors=True)
            raise
        print(f"Staged step {step} at {path}; persistent save pending", flush=True)
        self.pending = self.pool.submit(self._transfer, path, step, stamp, dict(progress))
        return previous, dict(event="checkpoint_stage", wait_s=ready-started,
                              local_save_s=time.perf_counter()-ready)

    def _transfer(self, path, step, stamp, progress):
        started = time.perf_counter()
        root = self.manager.root
        folder = root / f"checkpoint-{stamp}-step-{step:09d}"
        try:
            checksum = digest(path)
            stats = dict(event="checkpoint_transfer", checkpoint_bytes=path.stat().st_size,
                         local_hash_s=time.perf_counter()-started)
            meta = dict(step=step, utc=stamp, sha256=checksum)
            for attempt in range(1, 4):
                try:
                    root.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=root, prefix=".pending-") as tmp:
                        dest = Path(tmp) / "state.ckpt"
                        begin = time.perf_counter()
                        shutil.copyfile(path, dest)
                        copied = time.perf_counter()
                        if digest(dest) != checksum:
                            raise OSError("Checkpoint copy checksum mismatch")
                        stats.update(attempts=attempt, volume_copy_s=copied-begin,
                                     volume_hash_s=time.perf_counter()-copied)
                        self.manager._publish(Path(tmp), folder, meta, progress)
                    break
                except OSError as error:
                    if attempt == 3:
                        raise
                    warnings.warn(f"Step {step} transfer failed ({error}), retrying")
                    time.sleep(2 ** (attempt - 1))
            self.manager._rotate(folder, step)
        except Exception as error:
            raise RuntimeError(f"Step {step} persistence failed; snapshot retained at {path}") from error
        shutil.rmtree(path.parent)
        stats["transfer_s"] = time.perf_counter() - started
        return step, stats


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".ckpt.tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def s3_target(uri):
    import boto3

    bucket, _, key = uri[5:].partition("/")
    if not bucket or not key:
        raise ValueError("Expected s3://bucket/path/run.ckpt")
    return boto3.client("s3"), bucket, key


def onedrive_copy(source, destination):
    # A rolling checkpoint can have the same size and timestamp as its predecessor.
    subprocess.run(["rclone", "copyto", "--ignore-times", "--", str(source),
                    str(destination)], check=True)


def _timed_save(state, path, timing):
    # Keep torch.save on the destination volume. Measure caller-visible file
    # waits, including final flush/close, not network transit or server durability.
    class Writer:
        seconds = 0.0

        def write(self, data):
            start = time.perf_counter()
            size = stream.write(data)
            self.seconds += time.perf_counter() - start
            return size

        def flush(self):
            start = time.perf_counter()
            stream.flush()
            self.seconds += time.perf_counter() - start

    writer = Writer()
    with path.open("wb") as stream:
        start = time.perf_counter()
        torch.save(state, writer)
        end = time.perf_counter()
    timing.update(serialization_s=end - start - writer.seconds,
                  volume_write_s=writer.seconds + (time.perf_counter() - end))


def save_checkpoint(path, mirror, model, optimizer, scheduler, step, settings, announce=True,
                    progress=None, scaler=None, timing=None):
    state = dict(version=1, settings=settings, step=step, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if settings["device"] == "cuda" else None)
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if progress:
        state["dataset_state"] = progress
    if timing is None:
        atomic_write(path, lambda tmp: torch.save(state, tmp))
    else:
        atomic_write(path, lambda tmp: _timed_save(state, tmp, timing))
    if announce:
        print(f"Saved step {step} to {path}", flush=True)
    if not mirror:
        return
    try:
        if mirror.startswith("onedrive:"):
            onedrive_copy(path, mirror)
        elif mirror.startswith("s3://"):
            client, bucket, key = s3_target(mirror)
            client.upload_file(str(path), bucket, key)
        else:
            if not Path(mirror).parent.is_dir():
                raise FileNotFoundError("Mount the destination and create the mirror folder first")
            atomic_write(mirror, lambda tmp: shutil.copyfile(path, tmp))
        print(f"Mirrored step {step} to {mirror}", flush=True)
    except Exception as error:
        warnings.warn(f"Mirror failed at step {step}. Local checkpoint retained at {path}: {error}")


def read_checkpoint(source, settings, *, verified=False):
    if source.startswith(("s3://", "onedrive:")):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "download.ckpt"
            if source.startswith("onedrive:"):
                onedrive_copy(source, path)
            else:
                client, bucket, key = s3_target(source)
                client.download_file(bucket, key, str(path))
            return read_checkpoint(str(path), settings)
    source = Path(source)
    if source.is_dir():
        source = CheckpointManager.verify(source)
    elif not verified and source.name == "state.ckpt" and (source.parent / "COMPLETE").exists():
        CheckpointManager.verify(source.parent)
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state.get("version") != 1:
        raise ValueError("Unsupported checkpoint version")
    old = state["settings"]
    old.setdefault("grad_accum_steps", 1)
    if "precision" in settings and "precision" not in old:
        if old["device"] == "cpu":
            old["precision"] = "auto"
        else:
            old["precision"] = ("bf16" if next(iter(state["model"].values())).dtype == torch.bfloat16
                                else "fp32")
    changed = sorted(k for k in settings if settings[k] != old.get(k)
                     and not (k == "tokenizer_hash" and k not in old))
    if (settings.get("scheduler") == "constant" or settings.get("total_tokens")) and settings["steps"] >= old["steps"]:
        if "steps" in changed:
            changed.remove("steps")
    if changed:
        raise ValueError("Resume settings differ: " + ", ".join(changed))
    return state


def restore_training(state, optimizer, scheduler, scaler=None):
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
