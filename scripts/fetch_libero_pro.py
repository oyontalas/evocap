"""Fetch the three registered LIBERO-PRO perturbations into local benchmark data."""

from __future__ import annotations

import hashlib
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import requests

_REVISION = "c86fc3b8293185a6f373677018ff3e37f8391602"
_URL = f"https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/{_REVISION}"
_OBJECT = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
_SPATIAL = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
# The upstream filenames are unchanged even when the instruction and goal
# differ. Keep the BDDL and matching serialized initial states together.
_FILES = {
    f"bddl_files/libero_object_swap/{_OBJECT}.bddl":
        "fb1a2a7457cb6b885366915d470c1837830eb0b2422634483bb34380e33acf95",
    f"init_files/libero_object_swap/{_OBJECT}.pruned_init":
        "73bca978486a6dd218f53a950af06fe984cbb2498c1a3e6253f2e9a8b84df669",
    f"bddl_files/libero_object_task/{_OBJECT}.bddl":
        "3dcf0acdbafa28968d7b990520232eac3181b525ec1bcc96030dec172b64e2e2",
    f"init_files/libero_object_task/{_OBJECT}.pruned_init":
        "292758a37a733e44006270bbe706e14f83c086ff16517fca432f851817932340",
    f"bddl_files/libero_spatial_swap/{_SPATIAL}.bddl":
        "d48b60ebde545e9de0bae54a72633532833d9c5feea88687c0e020c27ee70269",
    f"init_files/libero_spatial_swap/{_SPATIAL}.pruned_init":
        "b03c5dcddce5c6e2cf687861caed0b677faab935ee5a1513a69eb4bb6caf5589",
}


class _ArrayReader(pickle.Unpickler):
    """Restrict the upstream protocol-4 pickle to its NumPy array constructors."""

    def find_class(self, module: str, name: str):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected constructor {module}.{name}")
        return allowed[module, name]


def _prepare_states(raw: bytes) -> bytes:
    """Re-encode the PRO zip for torch.load(weights_only=True) in the upstream loader."""
    import torch

    with zipfile.ZipFile(io.BytesIO(raw)) as archive, archive.open("archive/data.pkl") as entry:
        states = _ArrayReader(entry).load()
    if not isinstance(states, np.ndarray) or states.dtype != np.float64 or states.ndim != 2:
        raise ValueError("Expected a two-dimensional array of float64 initial states")
    buffer = io.BytesIO()
    torch.save(states, buffer, pickle_protocol=2)
    return buffer.getvalue()


def _write_new(path: Path, contents: bytes) -> None:
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == contents:
            return
        raise FileExistsError(f"Refusing to overwrite a different file at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(contents)


def fetch(root: Path) -> None:
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
        for relative, expected in _FILES.items():
            destination = root / relative
            is_state = destination.suffix == ".pruned_init"
            source = root / "source" / relative if is_state else destination
            if source.is_file():
                contents = source.read_bytes()
            else:
                response = session.get(f"{_URL}/{relative}", timeout=60)
                response.raise_for_status()
                contents = response.content
            if hashlib.sha256(contents).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {relative}")
            _write_new(source, contents)
            if is_state:
                _write_new(destination, _prepare_states(contents))


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "data" / "libero-pro"
    fetch(target)
    print(f"Verified {len(_FILES)} LIBERO-PRO files in {target}")
