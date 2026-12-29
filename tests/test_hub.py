import sys
import types

from sqlagent.hub import PATTERNS, make_uploader, restore


class FakeApi:
    calls = []
    fail = False

    def __init__(self, token=None):
        self.token = token

    def create_repo(self, repo_id, private, exist_ok):
        FakeApi.calls.append(("create_repo", repo_id, private, exist_ok))

    def upload_folder(self, **kw):
        if FakeApi.fail:
            raise OSError("network down")
        FakeApi.calls.append(("upload_folder", kw["repo_id"], kw["allow_patterns"], kw["commit_message"]))


def install(monkeypatch, snapshot):
    FakeApi.calls, FakeApi.fail = [], False
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeApi, snapshot_download=snapshot))


def test_uploader_creates_a_private_repo_and_survives_network_errors(monkeypatch, tmp_path):
    install(monkeypatch, None)
    logs = []
    on_save = make_uploader("me/ckpt", log=logs.append)
    on_save(tmp_path, 100)
    assert FakeApi.calls[0] == ("create_repo", "me/ckpt", True, True)
    assert FakeApi.calls[1] == ("upload_folder", "me/ckpt", PATTERNS, "step 100")
    FakeApi.fail = True
    on_save(tmp_path, 200)  # must not raise
    assert "upload failed at step 200" in logs[-1]


def test_restore_downloads_only_when_nothing_is_local(monkeypatch, tmp_path):
    def snapshot(repo_id, local_dir, allow_patterns, token):
        (tmp_path / "run").mkdir(exist_ok=True)
        (tmp_path / "run" / "state.pt").write_bytes(b"x")

    install(monkeypatch, snapshot)
    assert restore("me/ckpt", tmp_path / "run", log=lambda *_: None) is True
    assert restore("me/ckpt", tmp_path / "run", log=lambda *_: None) is False  # already present locally: no second download


def test_restore_without_a_repo_starts_fresh(monkeypatch, tmp_path):
    def snapshot(**kw):
        raise RuntimeError("404")

    install(monkeypatch, snapshot)
    logs = []
    assert restore("me/none", tmp_path / "run2", log=logs.append) is False and "no checkpoint restored" in logs[0]
