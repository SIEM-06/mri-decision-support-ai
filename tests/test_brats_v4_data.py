"""The version 4 patients come together from several folders without gaps or doubles."""

import hashlib
import io
import json

import pytest

from src.brats import v4_data
from src.brats.v4_data import fetch, file_names, join

SPLIT = {"train": ["BraTS-GLI-00001-000"], "val": ["BT0002"], "test": []}


def _fill(root, names):
    root.mkdir(parents=True)
    for name in names:
        (root / name).write_text(name)


def test_files_are_linked_per_patient_from_all_inputs(tmp_path):
    gli, utsw = file_names("BraTS-GLI-00001-000"), file_names("BT0002")
    _fill(tmp_path / "in/a/x", gli + ["BraTS-GLI-00009-000-t1c.nii.gz"])
    _fill(tmp_path / "in/b", utsw[:4])
    _fill(tmp_path / "in/c", utsw[4:])
    roots = [tmp_path / "in"]
    for _ in range(2):                          # a second session may do it again
        assert join(SPLIT, roots, tmp_path / "out") == 2
    assert {p.name for p in (tmp_path / "out/BT0002").iterdir()} == set(utsw)
    assert (tmp_path / "out/BraTS-GLI-00001-000" / gli[2]).read_text() == gli[2]
    assert not (tmp_path / "out/BraTS-GLI-00009-000").exists()
    _fill(tmp_path / "in/d", utsw[:1])
    with pytest.raises(ValueError, match="twice"):
        join(SPLIT, roots, tmp_path / "out")
    with pytest.raises(FileNotFoundError, match="missing"):
        join(SPLIT, [tmp_path / "in/a"], tmp_path / "out")


def test_downloads_are_checked_and_not_repeated(tmp_path, monkeypatch):
    names = file_names("BraTS-GLI-00001-000")
    content = {n: f"content of {n}".encode() for n in names}
    entries = [{"type": "file", "path": f"folder/{n}", "size": len(c), "lfs": {"oid": hashlib.sha256(c).hexdigest()}}
               for n, c in content.items()]
    asked = []

    class Reply(io.BytesIO):
        headers = {}

    def opened(url, **_):
        asked.append(url)
        return Reply(json.dumps(entries).encode() if "/tree/" in url else content[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(v4_data.urllib.request, "urlopen", opened)
    monkeypatch.setattr(v4_data.time, "sleep", lambda _: None)
    fetch(SPLIT, tmp_path)                      # the UTSW patient is not looked for here
    assert len(asked) == 6 and (tmp_path / "BraTS-GLI-00001-000" / names[4]).read_bytes() == content[names[4]]
    fetch(SPLIT, tmp_path)
    assert len(asked) == 7                      # only the list of files again
    (tmp_path / "BraTS-GLI-00001-000" / names[0]).unlink()
    content[names[0]] = b"something else"
    with pytest.raises(OSError, match="checksum"):
        fetch(SPLIT, tmp_path)
