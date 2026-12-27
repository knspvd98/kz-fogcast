import json

import pytest

from kz_minima.ml.artifacts import CONTRACT, load_bundle


def test_untrusted_bundle_fails_before_unpickling(tmp_path, monkeypatch):
    path = tmp_path / "bundle.pkl"
    path.write_bytes(b"invalid")
    path.with_suffix(".json").write_text(json.dumps({"contract": CONTRACT, "model_sha256": "0" * 64}))
    monkeypatch.setattr("pickle.loads", lambda _: pytest.fail("unpickled unchecked bytes"))
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(path)
