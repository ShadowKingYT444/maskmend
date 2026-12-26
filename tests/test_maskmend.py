"""Offline tests with a small synthetic scroll on disk. Run: python -m pytest -q tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend import gaps, io, masks, relation, repair
from maskmend.plan import join, make_patch, probe, wrong_object

LO, HI, F = 12000, 60000, 4
SHAPE = (640, 301, 330)          # odd size in y: tests the border rule


def write(root, lev, a, skip_zero):
    ch = (128,) * 3
    d = Path(root, str(lev))
    d.mkdir(parents=True)
    (d / ".zarray").write_text(json.dumps(dict(shape=a.shape, chunks=ch, dtype=a.dtype.str, fill_value=0, order="C", filters=None,
                                               dimension_separator="/", compressor=None, zarr_format=2)))
    for k in np.ndindex(*(-(-s // 128) for s in a.shape)):
        c = np.zeros(ch, a.dtype)
        q = a[tuple(slice(i * 128, i * 128 + 128) for i in k)]
        c[tuple(slice(0, s) for s in q.shape)] = q
        if c.any() or not skip_zero:
            p = d / f"{k[0]}/{k[1]}/{k[2]}"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(c.tobytes())


def pyramid(root, a, levels, skip_zero):
    Path(root).mkdir(parents=True)
    Path(root, ".zgroup").write_text('{"zarr_format": 2}')
    for lev in range(levels):
        write(root, lev, a, skip_zero)
        a = relation.half_even_mean8(a)


@pytest.fixture(scope="module")
def scroll(tmp_path_factory):
    """Original, true masked volume, damaged masked volume (one slab blank) and a second scan's mask, shifted by a known amount."""
    t = tmp_path_factory.mktemp("s")
    rng = np.random.default_rng(1)
    orig = rng.integers(20000, 65536, SHAPE, dtype="u2")
    g = relation.Grid(F, SHAPE)
    yy, xx = np.mgrid[:g.yx[0], :g.yx[1]]
    m = np.stack([(yy - 38 - 6 * np.sin(k / 25)) ** 2 + (xx - 41) ** 2 < (24 + 5 * np.cos(k / 18)) ** 2 for k in range(g.frames)])
    keep = g.expand(lambda a, b: m[a:b], 0, SHAPE[0], 0, SHAPE[1], 0, SHAPE[2])
    full = relation.window(orig, LO, HI) * keep
    bad = full.copy()
    k0, k1 = 64, 96
    z0, z1 = g.zrange(k0, k1)
    bad[z0:z1] = 0
    pyramid(t / "orig", orig, 3, False)
    pyramid(t / "true", full, 3, True)
    pyramid(t / "bad", bad, 3, True)
    off = np.array([8, 0, 0])                          # the second scan sees the scroll 8 voxels further in x
    big = np.zeros(SHAPE, "u1")
    big[:, :, 8:] = keep[:, :, :-8]
    pyramid(t / "second", big, 4, True)
    (t / "tr.json").write_text(json.dumps(dict(transformation_matrix=[[1, 0, 0, -8.0], [0, 1, 0, 0], [0, 0, 1, 0]])))
    pair = dict(name="synthetic", voxel_um=8.0, masked=str(t / "bad"), original=str(t / "orig"),
                source=dict(masked=str(t / "second"), transforms=[[str(t / "tr.json"), "inv"]]))
    return dict(t=t, pair=pair, m=m, full=full, bad=bad, z=(z0, z1), k=(k0, k1), grid=g)


def test_window_truncates():
    x = np.array([0, LO, LO + 188, LO + 189, HI, 65535], "u2")        # one step is (HI - LO) / 255 = 188.2
    assert relation.window(x, LO, HI).tolist() == [0, 0, 0, 1, 255, 255]


def test_half_even_mean_and_odd_border():
    a = np.zeros((2, 2, 3), "u1")
    a[:, :, 0] = [[1, 1], [1, 1]]                                         # sum 4 of 8 -> 0.5 -> 0
    a[:, :, 2] = 3
    assert relation.half_even_mean8(a)[0, 0].tolist() == [0, 3]
    a[:, :, 1] = 2                                                        # sum 12 -> 1.5 -> 2
    assert relation.half_even_mean8(a)[0, 0, 0] == 2


def test_probe_finds_window_and_grid(scroll):
    r = probe(scroll["pair"]["masked"], scroll["pair"]["original"])
    assert r["window"] == [LO, HI] and r["mask_grid"] == F and r["voxels_equal"] == 1.0


def test_detect_exact_frames(scroll):
    r = gaps.detect(scroll["pair"]["masked"], scroll["grid"], coarse_level=2)
    assert [g["frames"] for g in r["gaps"]] == [list(scroll["k"])] and r["gaps"][0]["kind"] == "inside"
    assert gaps.detect(str(scroll["t"] / "true"), scroll["grid"], coarse_level=2)["gaps"] == []


def test_blank_runs_ignores_a_tapering_end():
    taper = np.r_[np.zeros(20), np.linspace(0, 1000, 30), np.full(50, 1000), np.zeros(20)]
    assert [(a, b, k) for a, b, k, _ in gaps.blank_runs(taper)] == [(100, 120, "end")]


def test_sdf_interpolation_of_a_growing_disc():
    yy, xx = np.mgrid[:80, :80]
    d = lambda r: (yy - 40) ** 2 + (xx - 40) ** 2 < r * r
    m = masks.reconstruct(1, 10, d(10), d(30))
    assert abs(np.sqrt(m[4].sum() / np.pi) - 20) < 0.7


def test_open_end_drops_specks_behind_the_scroll_end():
    yy, xx = np.mgrid[:80, :80]
    d = lambda r, c=40: (yy - 40) ** 2 + (xx - c) ** 2 < r * r
    f = np.stack([d(20), d(15), d(8) | d(5, 70), d(0), d(6)])      # speck at the side, end of the scroll, speck behind the end
    masks.follow(f, d(20))
    assert f.sum((1, 2)).tolist() == [d(20).sum(), d(15).sum(), d(8).sum(), 0, 0]


def test_neighbour_with_another_object_is_ignored():
    yy, xx = np.mgrid[:80, :80]
    d = lambda r, c=40: (yy - 40) ** 2 + (xx - c) ** 2 < r * r
    soft = lambda a, b: np.repeat(d(15)[None].astype("f4"), b - a, 0)
    m = masks.reconstruct(1, 9, d(12, 66), d(15), soft)
    assert all((m[i] ^ d(15)).sum() < 30 for i in range(8))


def test_compressed_volume(scroll, tmp_path):
    import numcodecs
    c = numcodecs.Blosc("zstd", 3)
    for lev in range(3):
        for f in Path(scroll["t"], "bad", str(lev)).rglob("*"):
            q = tmp_path / "bad" / str(lev) / f.relative_to(scroll["t"] / "bad" / str(lev))
            if f.is_file():
                q.parent.mkdir(parents=True, exist_ok=True)
                raw = f.read_bytes()
                q.write_bytes(json.dumps({**json.loads(raw), "compressor": c.get_config()}).encode() if f.name == ".zarray" else c.encode(raw))
    b = repair.Builder(true_patch(scroll), tmp_path / "ov", masked=str(tmp_path / "bad"))
    b.run()
    a, w = io.Array(tmp_path / "ov", 1), io.Array(scroll["t"] / "true", 1)
    assert a.codec is not None
    ks = [k for k in b.touched(1) if w.chunk(k) is not None]
    assert ks and all((a.chunk(k) == w.chunk(k)).all() for k in ks)


def test_join_uses_only_the_same_object():
    yy, xx = np.mgrid[:60, :60]
    d = lambda r, c: ((yy - 30) ** 2 + (xx - c) ** 2 < r * r).astype("f4")
    a = np.stack([d(10, 20), d(10, 20)])
    join(a, np.stack([d(10, 25), d(5, 50)]))
    assert (a[0] == np.maximum(d(10, 20), d(10, 25))).all() and (a[1] == d(10, 20)).all()


def test_wrong_object():
    yy, xx = np.mgrid[:60, :60]
    d = lambda r, c=20: (yy - 30) ** 2 + (xx - c) ** 2 < r * r
    x = d(12)
    assert not wrong_object(d(8), x) and not wrong_object(d(14), x)       # tighter or wider outline: still the scroll
    assert wrong_object(d(12, 50), x) and wrong_object(d(2), x) and wrong_object(d(0), x)
    y = np.pad(d(6), ((0, 0), (0, 200)))                                  # tip of the scroll: the other outline also holds a big piece of case
    big = y.copy()
    big[:, 120:] = True
    assert not wrong_object(y, big)


def test_packed_lookup():
    a = np.random.default_rng(0).random((5, 9, 21)) > 0.5
    k, y, x = np.nonzero(np.ones(a.shape, bool))
    assert (masks.Packed.pack(a)[k, y, x] == a[k, y, x]).all()


def fitted_transform(rng):
    """A registration file as villa's transform_schema.json describes it: a rough matrix, and a spline that hits all landmarks exactly."""
    moving = rng.uniform(0, 4000, (40, 3))
    fixed = 0.3 * moving + np.array([50, -20, 9]) + 12 * np.sin(moving / 900) + 0.004 * moving[:, ::-1]
    m = np.hstack([0.3 * np.eye(3), [[40.0], [-10.0], [0.0]]])
    c0 = moving.mean(0)
    scale = float(np.linalg.norm(moving - c0, axis=1).max())
    u = (moving - c0) / scale
    k = -np.linalg.norm(u[:, None] - u[None], axis=-1)
    q = np.hstack([np.ones((len(u), 1)), u])
    y = fixed - (moving @ m[:, :3].T + m[:, 3])
    w = np.linalg.solve(np.block([[k, q], [q.T, np.zeros((4, 4))]]), np.vstack([y, np.zeros((4, 3))]))
    return dict(schema_version="1.2.0", transformation_matrix=m.tolist(), moving_landmarks=moving.tolist(), fixed_landmarks=fixed.tolist(),
                deformation=dict(model="thin-plate-spline", kernel="-r", centre=c0.tolist(), scale=scale, regularisation=0.0,
                                 control_points=moving.tolist(), weights=w[:-4].tolist(), affine=w[-4:].tolist()))


def test_transform_hits_the_landmarks():
    """The map has three parts: matrix, kernel sum, and the affine part of the spline. Without any of them the landmarks are missed."""
    d = fitted_transform(np.random.default_rng(3))
    t = masks.Transform(d)
    assert t.landmark_rms() < 1e-6
    x = np.random.default_rng(4).uniform(0, 4000, (200, 3))
    assert np.abs(t.inv(t.fwd(x)) - x).max() < 1e-2                    # the inverse uses the same complete formula
    moving, fixed = np.array(d["moving_landmarks"]), np.array(d["fixed_landmarks"])
    assert np.abs(t.inv(fixed) - moving).max() < 1e-2
    d["deformation"]["affine"] = np.zeros((4, 3)).tolist()
    assert masks.Transform(d).landmark_rms() > 1
    d["deformation"]["model"] = "b-spline"
    with pytest.raises(ValueError):
        masks.Transform(d)


@pytest.fixture(scope="module")
def patch(scroll):
    p = make_patch(scroll["pair"], log=lambda s: None)
    f = scroll["t"] / "patch.npz"
    p.save(f)
    return f


def test_mask_of_a_z_range(scroll, patch, monkeypatch):
    """z= gives the same slab as the full run. Slabs outside the range cost no work and are not reported as a wrong object."""
    a, b = repair.Patch.load(patch), make_patch(scroll["pair"], log=lambda s: None, z=(300, 310))
    assert a.gaps == b.gaps and np.array_equal(a.stacks[0].bits, b.stacks[0].bits)
    log, k = [], sum(scroll["k"]) // 2
    monkeypatch.setattr("maskmend.plan.lost_batches", lambda *a, **kw: [k])        # the small test pyramid has no level that is coarse enough
    p = make_patch(scroll["pair"], log=log.append, z=(639, 640))
    assert not p.gaps and not [s for s in log if "another object" in s or "widened" in s]


def test_patch_mask_is_close(scroll, patch):
    p = repair.Patch.load(patch)
    k0, k1 = scroll["k"]
    m, t = p.stacks[0].frames(k0, k1), scroll["m"][k0:k1]
    assert p.gaps == [scroll["z"]]
    assert (m & t).sum() / (m | t).sum() > 0.95      # radius is only 24 cells: 0.95 is about half a cell


def true_patch(scroll):
    """The same patch with the true mask: then the repair must give back the undamaged volume, bit for bit."""
    k0, k1 = scroll["k"]
    info = dict(name="t", masked=scroll["pair"]["masked"], original=scroll["pair"]["original"], voxel_um=8.0, shape=list(SHAPE),
                window=[LO, HI], mask_grid=F, gaps=[dict(kind="inside", frames=[k0, k1], z=list(scroll["z"]))], source=None)
    return repair.Patch(info, [masks.Packed.pack(scroll["m"][k0:k1], k0)])


def files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in Path(root).glob("[0-9]/*/*/*")}


def test_repair_is_bit_exact_at_all_levels_and_idempotent(scroll, tmp_path):
    out = tmp_path / "ov"
    repair.Builder(true_patch(scroll), out).run()
    got, want = files(out), files(scroll["t"] / "true")
    assert got and all(want[k] == v for k, v in got.items())
    # overlay over the damaged volume = the undamaged volume
    merged = {**files(scroll["t"] / "bad"), **got}
    assert merged == want
    s = repair.Builder(true_patch(scroll), out).run()
    assert s["built"] == 0 and files(out) == got


def test_resume_after_interruption_and_damaged_file(scroll, tmp_path):
    out = tmp_path / "ov"
    repair.Builder(true_patch(scroll), out).run()
    want = files(out)
    log = (out / ".maskmend.jsonl").read_text().splitlines()
    (out / ".maskmend.jsonl").write_text("\n".join(log[:len(log) // 2]) + '\n{"l": 0, "k"')      # cut in the middle of a line
    victim = sorted((out / "0").glob("*/*/*"))[0]
    victim.write_bytes(b"\0" * victim.stat().st_size)
    b = repair.Builder(true_patch(scroll), out)
    assert b.run()["built"] > 0
    assert files(out) == want
    n = repair.write_manifest(out)
    assert n == len({(json.loads(x)["l"], *json.loads(x)["k"]) for x in log})


def test_verify_accepts_good_and_rejects_changed(scroll, patch, tmp_path):
    from maskmend.verify import verify
    out = tmp_path / "ov"
    repair.Builder(repair.Patch.load(patch), out).run()
    r = verify(patch, out, n=None)
    assert r["ok"] and r["level0_chunks"] == r["level0_files"] > 0 and r["expected_chunks"] == len(list(out.glob("[0-9]/*/*/*")))
    p = sorted((out / "0").glob("*/*/*"))[0]
    good = p.read_bytes()
    b = bytearray(good)
    b[len(b) // 2] ^= 1
    p.write_bytes(b)
    assert not verify(patch, out, n=None)["ok"]
    p.write_bytes(good)
    (out / "0" / ".zarray").write_text("{}")
    assert not verify(patch, out)["ok"]


@pytest.mark.parametrize("level", [0, 1, 2])
def test_verify_finds_one_missing_chunk(scroll, patch, tmp_path, level):
    """One missing file must be found at every level, also when no voxel of it is in the random sample."""
    from maskmend.verify import verify
    out = tmp_path / "ov"
    repair.Builder(repair.Patch.load(patch), out).run()
    sorted((out / str(level)).glob("*/*/*"))[-1].unlink()
    r = verify(patch, out, n=1)
    assert r["missing_chunks"] == 1 and r["first_missing"].startswith(f"{level}/") and not r["ok"]


def test_verify_of_a_sample(scroll, patch, tmp_path):
    """complete=False says nothing about missing chunks, but it still finds a wrong voxel."""
    from maskmend.verify import verify
    out = tmp_path / "o"
    b = repair.Builder(repair.Patch.load(patch), out)
    b.chunk(1, b.touched(1)[0])
    r = verify(patch, out, n=None, complete=False)
    wrong = ("gap_wrong_values", "gap_nonzero_outside_mask", "kept_changed", "pyramid_wrong_voxels")
    assert "ok" not in r and "missing_chunks" not in r and r["level0_chunks"] > 0 and r["pyramid_chunks"] == 1 and not any(r[k] for k in wrong)
    f = sorted(q for q in (out / "0").glob("*/*/*") if q.is_file())[0]
    a = b.levels[0]
    c = a.decode(f.read_bytes()).copy()
    c[5:9, 5:9, 5:9] ^= 1
    f.write_bytes(a.encode(c))
    r = verify(patch, out, n=None, complete=False)
    assert any(r[k] for k in wrong)
    assert not verify(patch, out, n=None)["ok"]


def test_verify_rejects_a_missing_or_empty_folder(scroll, patch, tmp_path):
    from maskmend.verify import verify
    assert not verify(patch, tmp_path / "nothing")["ok"]
    (tmp_path / "empty").mkdir()
    assert not verify(patch, tmp_path / "empty")["ok"]


def test_verify_without_level0_and_with_one_slab(scroll, patch, tmp_path):
    from maskmend.verify import verify
    p = repair.Patch.load(patch)
    out = tmp_path / "ov"
    repair.Builder(p, out, keep_level0=False).run()
    assert verify(p, out, n=None, level0=False)["ok"]
    assert not verify(p, out, n=None)["ok"]                    # level 0 was asked for, but it is not there
    sorted((out / "1").glob("*/*/*"))[0].unlink()
    assert verify(p, out, level0=False)["missing_chunks"] == 1
    # a second, imaginary slab: the overlay does not hold it
    info = dict(p.info, gaps=p.info["gaps"] + [dict(kind="inside", frames=[20, 24], z=[78, 94])])
    two = repair.Patch(info, p.stacks + [masks.Packed.pack(scroll["m"][20:24], 20)])
    out = tmp_path / "ov2"
    repair.Builder(two.only((254, 300)), out).run()
    assert two.only((254, 300)).gaps == p.gaps
    assert verify(two, out, z=(254, 300))["ok"]
    assert not verify(two, out)["ok"]


def test_reader_without_and_with_overlay(scroll, tmp_path):
    from maskmend.reader import open_repaired
    out = tmp_path / "ov"
    p = true_patch(scroll)
    repair.Builder(p, out).run()
    for ov in (None, str(out)):
        g = open_repaired(p, ov, exact=ov is None)
        for lev, a in (("0", scroll["full"]),):
            assert np.array_equal(g[lev][200:420, 90:200, 100:210], a[200:420, 90:200, 100:210])
        want = relation.half_even_mean8(relation.half_even_mean8(scroll["full"]))
        assert np.array_equal(g["2"][:], want)


def test_reader_lists_its_levels(scroll, patch):
    from maskmend.reader import open_repaired
    assert sorted(open_repaired(patch)) == ["0", "1", "2"]


def test_quick_coarse_levels_are_close(scroll):
    # white noise beyond the window is the worst case for averaging before clipping; real scans are far closer
    b = repair.Builder(true_patch(scroll), None)
    for lev in (1, 2):
        k = [q for q in b.touched(lev)][0]
        want = np.frombuffer((scroll["t"] / "true" / str(lev) / "/".join(map(str, k))).read_bytes(), "u1").reshape((128,) * 3)
        d = np.abs(b.approx(lev, k).astype(int) - want)
        assert d.max() <= 20 and (d <= 1).mean() > 0.98


def test_reference_file(scroll, tmp_path):
    out = tmp_path / "ov"
    p = true_patch(scroll)
    repair.Builder(p, out).run()
    dest, n = repair.write_references(out, p)
    refs = json.loads(dest.read_text())["refs"]
    local = lambda v: Path(v[0].removeprefix("file://")).read_bytes()
    vol = {k: local(v) for k, v in refs.items() if isinstance(v, list)}
    assert vol == files(scroll["t"] / "true")
    pytest.importorskip("fsspec")
    pytest.importorskip("aiohttp")
    import zarr
    from maskmend.reader import open_refs
    a, b = open_refs(dest)["0"][:], zarr.open_group(scroll["t"] / "true", mode="r")["0"][:]
    assert np.array_equal(a, b)
    # an overlay that holds only a part of the slabs: every published chunk must still be there
    for f in (out / "0").glob("*/*/*"):
        f.unlink()
    refs = json.loads(repair.write_references(out, p)[0].read_text())["refs"]
    published = files(Path(p.info["masked"]))
    assert published and all(k in refs for k in published)
    assert all(local(refs[k]) == v for k, v in published.items() if k.startswith("0/") and isinstance(refs[k], list))


def test_network_error_is_not_a_gap(monkeypatch):
    class R:
        status_code, content, headers = 503, b"", {}

    class S:
        def get(self, *a, **k):
            return R()
    monkeypatch.setattr(io, "session", lambda: S())
    monkeypatch.setattr(io.time, "sleep", lambda s: None)
    with pytest.raises(IOError):
        io.get_bytes("https://example.org/x")
