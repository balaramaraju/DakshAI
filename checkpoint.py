"""Local checkpoint history and explicit single-file checkpoint helpers."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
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

    def save(self, model, optimizer, scheduler, step, settings, progress=None, scaler=None):
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        folder = self.root / f"checkpoint-{stamp}-step-{step:09d}"
        tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".pending-"))
        try:
            path = tmp / "state.ckpt"
            save_checkpoint(path, None, model, optimizer, scheduler, step, settings,
                            announce=False, progress=progress, scaler=scaler)
            meta = dict(step=step, utc=stamp, sha256=digest(path))
            if progress:
                (tmp / "dataset_state.json").write_text(json.dumps(progress, indent=2), encoding="utf8")
            (tmp / "COMPLETE").write_text(json.dumps(meta), encoding="utf8")
            tmp.rename(folder)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        print(f"Saved step {step} to {folder / 'state.ckpt'}", flush=True)
        for old in self.entries()[3:]:
            if old == folder or {p.name for p in old.iterdir()} - {"state.ckpt", "COMPLETE", "dataset_state.json"}:
                continue
            (old / "COMPLETE").unlink()
            (old / "state.ckpt").unlink(missing_ok=True)
            (old / "dataset_state.json").unlink(missing_ok=True)
            old.rmdir()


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


def save_checkpoint(path, mirror, model, optimizer, scheduler, step, settings, announce=True,
                    progress=None, scaler=None):
    state = dict(version=1, settings=settings, step=step, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if settings["device"] == "cuda" else None)
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if progress:
        state["dataset_state"] = progress
    atomic_write(path, lambda tmp: torch.save(state, tmp))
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
