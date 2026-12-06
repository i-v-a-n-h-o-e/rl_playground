"""Exercise failures without depending on either local checkpoint."""

import pytest
from reference import digest, manifest
from verify import check_protocol, compare_driver

from chauffeur_evader.chauffeur_evaluation import EpisodeResult


def test_model_preflight(tmp_path):
    spec = manifest()
    path = tmp_path / "absent.zip"
    spec["model"]["path"] = str(path)
    with pytest.raises(FileNotFoundError):
        check_protocol(spec)
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        check_protocol(spec)
    spec["model"]["sha256"] = digest(path)
    spec["settings"]["clearance"] = 0
    with pytest.raises(ValueError, match="protocol"):
        check_protocol(spec)


def test_grid_requires_each_ordered_pair_and_time(capsys):
    a, b = (1.0, 1.0), (2.0, 2.0)
    hit = EpisodeResult(a, "capture", 1.0)
    limit = EpisodeResult(b, "time_limit", None)
    expected = [hit, limit]
    tol = manifest()["absolute_tolerance"]["capture_time"]
    for bad in ([hit], [hit, hit], [limit, hit], [hit, limit, limit]):
        with pytest.raises(ValueError):
            compare_driver("ppo", expected, bad, tol)
    near = EpisodeResult(a, "capture", 1 + tol / 2)
    assert compare_driver("ppo", expected, [near, limit], tol) == 0
    capsys.readouterr()
    late = EpisodeResult(a, "capture", 1.25)
    unknown = EpisodeResult(b, "unsupported", None)
    assert compare_driver("ppo", expected, [late, unknown], tol) == 2
    log = capsys.readouterr().out
    assert "unsupported=1" in log and "max |Δt|=0.25" in log and str(hit) in log
