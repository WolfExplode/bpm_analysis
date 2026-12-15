from zipfile import ZipFile

import pytest

from benchmarking.adapters.ppke import recordings, s1_labels


def test_ppke_separates_states_and_excludes_end():
    data = b"Location;Value\r\n0.04;S1\r\n0.44;S1\r\n1;S1\r\n0.2;S2\r\n"
    assert s1_labels(data, 1) == ([0.04, 0.44], 1)


@pytest.mark.parametrize("rows", ["nan;S1", "-1;S1", "1;S1", "0;S1\n0;S1", "0;S1\n0.2;X"])
def test_ppke_rejects_invalid_or_empty_references(rows):
    with pytest.raises(ValueError):
        s1_labels(("Location;Value\n" + rows).encode(), 1)


def test_ppke_requires_matching_paths(tmp_path):
    with ZipFile(tmp_path / "normal_fpcg.zip", "w") as archive:
        archive.writestr("a/sample.wav", b"")
        archive.writestr("b/sample.csv", b"")
    with pytest.raises(ValueError, match="Missing audio or labels"):
        list(recordings(tmp_path))
