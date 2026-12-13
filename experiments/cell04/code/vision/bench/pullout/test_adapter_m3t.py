"""Tests of adapters/m3t.py that need no docker and no tracker run. Run: ~/venvs/sim/bin/python -m pytest -q test_adapter_m3t.py
Skipped when the plug mesh is not exported (third_party/m3t/export_plug_mesh.py)."""
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "adapters"))
sys.path.insert(0, str(HERE))
import m3t  # noqa: E402


@pytest.fixture(scope="module")
def method():
    if not (m3t.DEFAULT_MESH / f"{m3t.BODY}.obj").exists():
        pytest.skip("plug mesh not exported")
    m = m3t.M3T()
    m.setup(SimpleNamespace(options={}, workdir="/tmp", calibration=[], log=lambda *_: None, notes=[]))
    return m


def test_no_displacement_no_correction(method):
    c = method.correction_from_plug(method.init_T_cam_plug())
    assert max(abs(c["dx_mm"]), abs(c["dy_mm"]), abs(c["dz_mm"]), abs(c["dyaw_deg"])) < 1e-6


def test_plug_moved_in_the_camera_frame_is_a_tool_correction_of_the_same_size(method):
    T = method.init_T_cam_plug()
    D = np.eye(4)
    D[:3, 3] = [0.004, -0.002, 0.0]          # cam frame: x right, y down, z forward; move 4 mm, -2 mm in the image plane
    c = method.correction_from_plug(D @ T)
    assert np.linalg.norm([c["dx_mm"], c["dy_mm"], c["dz_mm"]]) == pytest.approx(np.hypot(4, 2), abs=0.05)


def test_intrinsics_scale_with_pixel_centre_convention(method):
    img = np.zeros((768, 1024, 3), np.uint8)
    K, D = method.intrinsics_for(img)
    K0 = np.array(method.cal["K"])
    assert K[0, 0] == pytest.approx(K0[0, 0] / 2)
    assert K[0, 2] == pytest.approx((K0[0, 2] + .5) / 2 - .5)
    assert len(D) == 14


def test_read_poses():
    text = ("frame,body,tx_m,ty_m,tz_m,qw,qx,qy,qz,sig_r1_deg,sig_r2_deg,sig_r3_deg,sig_t1_mm,sig_t2_mm,sig_t3_mm,time_ms\n"
            "0,b,0.001,0.002,0.15,1,0,0,0,1,2,3,0.1,0.2,0.3,8.5\n1,b,0.0,0.0,0.16,1,0,0,0,1,2,3,0.1,0.2,0.3,7.5\n")
    p = m3t.read_poses(text)
    assert len(p) == 2 and p[0]["T"][2, 3] == pytest.approx(0.15) and p[1]["sig_t_mm"] == [0.1, 0.2, 0.3] and p[1]["time_ms"] == 7.5


def test_sequence_files_are_written(tmp_path):
    img = np.zeros((48, 64, 3), np.uint8)
    K = np.array([[50., 0, 32], [0, 50., 24], [0, 0, 1]])
    m3t.write_sequence(tmp_path, [img, img], K, np.eye(4), 0.2, 5)
    for f in ("camera.yaml", "config.yaml", f"{m3t.BODY}_detector.yaml", "images/frame_0.png", "images/frame_1.png"):
        assert (tmp_path / f).exists()
    assert "n_corr_iterations: 5" in (tmp_path / "config.yaml").read_text()


# ---------------------------------------------------------------------------------------------------- region-model cache (security)
def _runner(tmp_path):
    return m3t.Runner(cache=tmp_path / "cache" / "m3t_models")


def test_default_cache_is_private_per_user_dir():
    assert m3t.DEFAULT_CACHE == pathlib.Path.home() / ".cache" / "vision-bench" / "m3t_models"
    assert "tmp" not in str(m3t.DEFAULT_CACHE).split("/")[:2]


def test_cache_dir_is_created_0700_and_roundtrips(tmp_path):
    r = _runner(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "sfp_plug_region_model.bin").write_bytes(b"model-bytes")
    r.cache_store("k1", src)
    assert (r.cache_root.stat().st_mode & 0o777) == 0o700
    dst = tmp_path / "dst"
    dst.mkdir()
    assert r.cache_load("k1", dst) == 1
    assert (dst / "sfp_plug_region_model.bin").read_bytes() == b"model-bytes"


def test_tampered_cache_file_is_not_loaded(tmp_path):
    r = _runner(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.bin").write_bytes(b"good")
    r.cache_store("k1", src)
    (r.cache_root / "k1" / "a.bin").write_bytes(b"evil")
    dst = tmp_path / "dst"
    dst.mkdir()
    assert r.cache_load("k1", dst) == 0 and not list(dst.iterdir())


def test_other_key_or_missing_manifest_loads_nothing(tmp_path):
    r = _runner(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    assert r.cache_load("nokey", dst) == 0


def test_group_or_world_writable_cache_dir_is_refused(tmp_path):
    r = _runner(tmp_path)
    r.cache_root.mkdir(parents=True, mode=0o700)
    r.cache_root.chmod(0o777)
    with pytest.raises(PermissionError):
        r.cache_load("k", tmp_path)


def test_symlinked_cache_dir_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "cache" / "m3t_models"
    link.parent.mkdir()
    link.symlink_to(real)
    with pytest.raises(PermissionError):
        m3t.Runner(cache=link).cache_load("k", tmp_path)


def test_cache_key_depends_on_mesh_and_radius(tmp_path):
    (tmp_path / f"{m3t.BODY}.obj").write_text("v 0 0 0\n")
    (tmp_path / f"{m3t.BODY}.yaml").write_text("a: 1\n")
    k1 = m3t.cache_key(tmp_path, 0.2)
    assert k1 == m3t.cache_key(tmp_path, 0.2) and k1 != m3t.cache_key(tmp_path, 0.3)
    (tmp_path / f"{m3t.BODY}.obj").write_text("v 0 0 1\n")
    assert k1 != m3t.cache_key(tmp_path, 0.2)
    assert len(k1) == 64
