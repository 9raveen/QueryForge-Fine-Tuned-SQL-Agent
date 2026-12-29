"""Keep training checkpoints safe off the (disposable) Kaggle disk: private Hugging Face repo, upload on save, restore on start."""

from __future__ import annotations

from pathlib import Path

PATTERNS = ["adapter-latest/*", "adapter-final/*", "state.pt", "train_log.jsonl", "train_summary.json", "config.json"]


def make_uploader(repo_id: str, token: str | None = None, log=print):
    """Returns on_save(out_dir, step). Upload failures are logged, never fatal: a broken network must not kill a 4-hour run."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, private=True, exist_ok=True)

    def on_save(out_dir, step: int) -> None:
        try:
            api.upload_folder(repo_id=repo_id, folder_path=str(out_dir), allow_patterns=PATTERNS, commit_message=f"step {step}")
            log(f"uploaded checkpoint (step {step}) to {repo_id}")
        except Exception as exc:  # noqa: BLE001
            log(f"WARNING: checkpoint upload failed at step {step}: {exc}")

    return on_save


def restore(repo_id: str, out_dir, token: str | None = None, log=print) -> bool:
    """Download an earlier run's checkpoint into out_dir if one exists and none is present locally."""
    out = Path(out_dir)
    if (out / "state.pt").exists():
        return False
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_dir=str(out), allow_patterns=PATTERNS, token=token)
    except Exception as exc:  # noqa: BLE001  (no repo yet, or offline: start fresh)
        log(f"no checkpoint restored from {repo_id}: {type(exc).__name__}")
        return False
    ok = (out / "state.pt").exists()
    log(f"restored checkpoint from {repo_id}" if ok else f"{repo_id} has no resumable checkpoint")
    return ok
