import hashlib
import io
import pickle
import zipfile

import numpy as np
import pytest

from scripts import fetch_libero_pro as pro


def test_rejects_changed_source_before_decoding(tmp_path, monkeypatch):
    key = "init_files/suite/init.pruned_init"
    path = tmp_path / "source" / key
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(pro, "_FILES", {key: hashlib.sha256(b"expected").hexdigest()})
    with pytest.raises(ValueError, match="SHA-256"):
        pro.fetch(tmp_path)
    assert path.read_bytes() == b"corrupt"
    assert not (tmp_path / key).exists()


def test_preserves_existing_state(tmp_path):
    path = tmp_path / "other.pruned_init"
    pro._write_new(path, b"old")
    pro._write_new(path, b"old")
    with pytest.raises(FileExistsError):
        pro._write_new(path, b"new")
    assert path.read_bytes() == b"old"


def test_rejects_non_array_constructors():
    data = pickle.dumps(complex(1, 2), protocol=4)
    with pytest.raises(pickle.UnpicklingError, match="Unexpected constructor"):
        pro._ArrayReader(io.BytesIO(data)).load()


def test_prepared_state_values_and_offline_reuse(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    states = np.linspace(-1.0, 1.0, 24).reshape(4, 6)
    key = "init_files/suite/init.pruned_init"
    source = tmp_path / "source" / key
    source.parent.mkdir(parents=True)
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(states, protocol=4))
    raw = source.read_bytes()
    monkeypatch.setattr(pro, "_FILES", {key: hashlib.sha256(raw).hexdigest()})
    pro.fetch(tmp_path)
    pro.fetch(tmp_path)
    assert source.read_bytes() == raw
    with torch.serialization.safe_globals(
        [np.core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.Float64DType]
    ):
        loaded = torch.load(tmp_path / key, weights_only=True)
    np.testing.assert_array_equal(states, loaded, strict=True)
