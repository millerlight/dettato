"""the hub layer goes quiet when the weights already sit in the local cache."""
from dettato import hub


def test_a_cached_file_never_reaches_the_hub(monkeypatch, tmp_path):
    fake = tmp_path / "config.json"
    fake.write_text("{}")
    monkeypatch.delenv("DETTATO_WEIGHTS", raising=False)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda repo, f, revision=None: str(fake))

    def boom(*a, **kw):
        raise AssertionError("the Hub must not be contacted for a file that is already cached")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", boom)
    assert hub.fetch("grouper", "config.json") == str(fake)
    assert hub.all_cached() is True


def test_a_missing_file_still_downloads(monkeypatch):
    monkeypatch.delenv("DETTATO_WEIGHTS", raising=False)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda repo, f, revision=None: None)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo, f, revision=None: "/dl/" + f)
    assert hub.fetch("drums", "model.safetensors") == "/dl/model.safetensors"
    assert hub.all_cached() is False


def test_weights_inside_a_frozen_app_come_first(monkeypatch, tmp_path):
    """A packaged app may carry the weights (build.sh --offline); then not even the cache is asked."""
    inside = tmp_path / "weights" / "dettato-drums"
    inside.mkdir(parents=True)
    (inside / "config.json").write_text("{}")
    monkeypatch.delenv("DETTATO_WEIGHTS", raising=False)
    monkeypatch.setattr(hub.sys, "frozen", True, raising=False)
    monkeypatch.setattr(hub.sys, "_MEIPASS", str(tmp_path), raising=False)

    def boom(*a, **kw):
        raise AssertionError("weights inside the app need neither the cache nor the Hub")

    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", boom)
    assert hub.bundled_dir() == tmp_path / "weights"
    assert hub.fetch("drums", "config.json") == str(inside / "config.json")


def test_a_plain_python_run_has_no_bundled_weights(monkeypatch):
    monkeypatch.delenv("DETTATO_WEIGHTS", raising=False)
    monkeypatch.delattr(hub.sys, "frozen", raising=False)
    assert hub.bundled_dir() is None
