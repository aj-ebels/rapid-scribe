"""Unit tests for transcription model download behavior."""
from app import transcription


def test_download_retries_closed_huggingface_client(monkeypatch):
    calls = []
    resets = []

    def fake_reset():
        resets.append(True)

    def fake_download(_model_id):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("Cannot send a request, as the client has been closed.")

    monkeypatch.setattr(transcription, "_reset_huggingface_hub_http_client", fake_reset)
    monkeypatch.setattr(transcription, "_download_transcription_model_once", fake_download)
    monkeypatch.setattr(transcription, "clear_transcription_model_cache", lambda: None)
    monkeypatch.setattr(transcription, "diag", lambda *args, **kwargs: None)

    ok, err = transcription.download_transcription_model("example/model")

    assert ok is True
    assert err is None
    assert len(calls) == 2
    assert len(resets) == 2


def test_download_formats_closed_client_after_retry(monkeypatch):
    def fake_download(_model_id):
        raise RuntimeError("Cannot send a request, as the client has been closed.")

    monkeypatch.setattr(transcription, "_reset_huggingface_hub_http_client", lambda: None)
    monkeypatch.setattr(transcription, "_download_transcription_model_once", fake_download)
    monkeypatch.setattr(transcription, "diag", lambda *args, **kwargs: None)

    ok, err = transcription.download_transcription_model("example/model")

    assert ok is False
    assert "download connection was closed unexpectedly" in err
    assert "Cannot send a request" not in err


def test_download_retries_hub_lookup_error(monkeypatch):
    calls = []

    def fake_download(_model_id):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError(
                "An error happened while trying to locate the files on the Hub and we cannot find "
                "the appropriate snapshot folder for the specified revision on the local disk."
            )

    monkeypatch.setattr(transcription, "_reset_huggingface_hub_http_client", lambda: None)
    monkeypatch.setattr(transcription, "_download_transcription_model_once", fake_download)
    monkeypatch.setattr(transcription, "clear_transcription_model_cache", lambda: None)
    monkeypatch.setattr(transcription, "diag", lambda *args, **kwargs: None)

    ok, err = transcription.download_transcription_model("example/model")

    assert ok is True
    assert err is None
    assert len(calls) == 2


def test_download_formats_hub_lookup_error_after_retry(monkeypatch):
    def fake_download(_model_id):
        raise RuntimeError(
            "An error happened while trying to locate the files on the Hub and we cannot find "
            "the appropriate snapshot folder for the specified revision on the local disk."
        )

    monkeypatch.setattr(transcription, "_reset_huggingface_hub_http_client", lambda: None)
    monkeypatch.setattr(transcription, "_download_transcription_model_once", fake_download)
    monkeypatch.setattr(transcription, "diag", lambda *args, **kwargs: None)

    ok, err = transcription.download_transcription_model("example/model")

    assert ok is False
    assert "could not reach Hugging Face" in err
    assert "appropriate snapshot folder" not in err


def test_standard_model_falls_back_to_direct_download(monkeypatch):
    hub_calls = []
    direct_calls = []

    def fake_hub_download(_model_id):
        hub_calls.append(True)
        raise RuntimeError("Cannot send a request, as the client has been closed.")

    def fake_direct_download(model_id):
        direct_calls.append(model_id)

    monkeypatch.setattr(transcription, "_reset_huggingface_hub_http_client", lambda: None)
    monkeypatch.setattr(transcription, "_download_transcription_model_once", fake_hub_download)
    monkeypatch.setattr(transcription, "_download_int8_repo_files_to_app_dir", fake_direct_download)
    monkeypatch.setattr(transcription, "clear_transcription_model_cache", lambda: None)
    monkeypatch.setattr(transcription, "diag", lambda *args, **kwargs: None)

    ok, err = transcription.download_transcription_model(transcription.STANDARD_TRANSCRIPTION_MODEL)

    assert ok is True
    assert err is None
    assert len(hub_calls) == 2
    assert direct_calls == [transcription.STANDARD_TRANSCRIPTION_MODEL]


def _hub_repo(tmp_path, monkeypatch, files):
    from huggingface_hub import constants, scan_cache_dir

    repo = tmp_path / "hub" / ("models--" + transcription.STANDARD_TRANSCRIPTION_MODEL.replace("/", "--"))
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a" * 40)
    for f in files:
        (snapshot / f).write_text("x")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda: scan_cache_dir(tmp_path / "hub"))
    monkeypatch.setattr(transcription, "_get_app_model_root", lambda: tmp_path / "models")
    return snapshot


def test_partial_download_is_not_reported_as_installed(monkeypatch, tmp_path):
    snapshot = _hub_repo(tmp_path, monkeypatch, ["config.json"])
    assert not transcription.is_model_installed()
    # An older install has no nemo128.onnx; it still loads, so it still counts.
    for f in transcription.LOAD_REQUIRED_FILES:
        (snapshot / f).write_text("x")
    assert transcription.is_model_installed()
    assert transcription.installed_model_size() == "4 B"


def test_uninstall_removes_both_copies_and_leaves_other_models(monkeypatch, tmp_path):
    snapshot = _hub_repo(tmp_path, monkeypatch, transcription.LOAD_REQUIRED_FILES)
    other = tmp_path / "hub" / "models--someone--else" / "snapshots" / ("b" * 40)
    other.mkdir(parents=True)
    (other / "model.onnx").write_text("x")
    app_copy = tmp_path / "models" / transcription.STANDARD_TRANSCRIPTION_MODEL.replace("/", "--")
    app_copy.mkdir(parents=True)
    for f in transcription.INT8_ONLY_FILES:
        (app_copy / f).write_text("x")

    assert transcription.uninstall_transcription_model() == (True, None)

    assert not transcription.is_model_installed()
    assert not app_copy.exists()
    assert not snapshot.exists()
    assert (other / "model.onnx").exists()


def test_uninstall_without_a_hugging_face_cache(monkeypatch, tmp_path):
    from huggingface_hub import constants, scan_cache_dir

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "none"))
    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda: scan_cache_dir(tmp_path / "none"))
    monkeypatch.setattr(transcription, "_get_app_model_root", lambda: tmp_path / "models")
    assert transcription.uninstall_transcription_model() == (True, None)


def test_download_progress_counts_the_furthest_bar_of_each_file(monkeypatch, tmp_path):
    monkeypatch.setattr(transcription, "_get_app_model_root", lambda: tmp_path)
    monkeypatch.setattr(transcription, "_hub_progress", {})
    written, received = (transcription._progress_recorder("a.onnx")(total=100, desc="x") for _ in range(2))
    received.update(60)
    written.update(20)
    transcription._progress_recorder("b.onnx")(total=10, initial=4).update(1)
    assert transcription.downloaded_model_bytes() == 65
