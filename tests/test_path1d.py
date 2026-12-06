"""Diffusion along a path: the spline traced on a path image, tracks projected onto it, and the 1D analysis."""

import threading

import numpy as np
import polars as pl
import pytest
from diffusionkit import Acquisition
from diffusionkit.gridpost.likelihood import brownian_loglik_batch

from napari_gemscape2 import path1d
from napari_gemscape2.diffusion import (
    MSDWindow,
    analyze_posteriors,
    msd_fits_blur_free,
    msd_track_table,
    posterior_options,
    tracks_to_diffusionkit_df,
)
from napari_gemscape2.regions import Region, Regions

H, W = 96, 160


def _arc(n=400):
    """A gentle arc across the frame, (x, y) px, and its true length."""
    x = np.linspace(15, 145, n)
    y = 48 + 18 * np.sin((x - 15) / 130 * np.pi)
    return x, y, float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def _path_image(seed=0):
    rng = np.random.default_rng(seed)
    x, y, _ = _arc()
    yy, xx = np.mgrid[:H, :W]
    img = np.full((H, W), 100.0)
    for xi, yi in zip(x[::2], y[::2]):
        img += 60 * np.exp(-((yy - yi) ** 2 + (xx - xi) ** 2) / (2 * 1.5**2))
    return rng.poisson(img).astype(float)


def _painted():
    """A region painted over the arc, generously."""
    x, y, _ = _arc()
    yy, xx = np.mgrid[:H, :W]
    labels = np.zeros((H, W), dtype=np.uint16)
    for xi, yi in zip(x[::4], y[::4]):
        labels[(yy - yi) ** 2 + (xx - xi) ** 2 <= 36] = 1
    return labels, Regions(table={1: Region("dendrite")})


@pytest.fixture(scope="module")
def network():
    labels, regions = _painted()
    enhancement = path1d.enhance_path_image(_path_image())
    return path1d.fit_path_network(enhancement, labels, regions, path1d.PathSettings(gap_threshold_px=2.0))


def test_the_spline_follows_the_dendrite(network):
    x, y, length = _arc()
    assert len(network) >= 1
    # Most of the arc is covered, and every spline point is on it.
    assert network.total_length_px > 0.8 * length
    ref = np.column_stack([x, y])
    for seg in network.segments:
        d = np.min(np.hypot(*(seg.points[:, None, :] - ref[None]).transpose(2, 0, 1)), axis=1)
        assert np.median(d) < 1.5
        assert seg.region == 1 and seg.region_class == "dendrite"


def test_an_unthresholded_region_falls_back_to_the_painted_pixels():
    labels, regions = _painted()
    blank = path1d.PathEnhancement(np.zeros((H, W)), np.zeros((H, W)), np.zeros((H, W), bool))
    net = path1d.fit_path_network(blank, labels, regions, path1d.PathSettings(gap_threshold_px=2.0))
    assert len(net) >= 1 and all(c.from_mask for c in net.components)
    assert path1d.fit_path_network(blank, labels, regions, path1d.PathSettings(fallback_to_mask=False)).segments == []


def test_splines_round_trip_in_the_old_layout(network, tmp_path):
    import h5py

    path = tmp_path / "splines.h5"
    path1d.write_splines(path, network)
    back = path1d.read_splines(path)
    assert [s.segment_id for s in back.segments] == [s.segment_id for s in network.segments]
    for a, b in zip(back.segments, network.segments):
        np.testing.assert_allclose(a.x, b.x)
        assert a.s0 == pytest.approx(b.s0)
    # What spline_projection.py reads.
    with h5py.File(path) as hf:
        comp = hf[next(iter(hf.keys()))]
        assert "segments" in comp and "x" in comp["segments"]["segment_0"]


def _straight():
    seg = path1d.PathSegment(0, np.linspace(10, 110, 201), np.full(201, 40.0), region=1)
    return path1d.PathNetwork([seg])


# --- the skeleton tracer ------------------------------------------------------------------------


def _render(curves, shape=(160, 200), noise=3.4, seed=0):
    """A path image: each curve ((n, 2) as (y, x), dense) a Gaussian ridge of the given amplitude and sigma
    over a background of 101, with Gaussian noise -- the WT red images' levels."""
    from scipy.spatial import cKDTree

    yy, xx = np.mgrid[: shape[0], : shape[1]]
    pix = np.column_stack([yy.ravel(), xx.ravel()])
    img = np.full(shape, 101.0)
    for pts, amp, sigma in curves:
        d, i = cKDTree(pts).query(pix)
        a = np.broadcast_to(np.asarray(amp, dtype=float), (len(pts),))[i]
        img += (a * np.exp(-0.5 * (d / sigma) ** 2)).reshape(shape)
    return np.random.default_rng(seed).normal(img, noise)


def _dense(fn, n=4000):
    from napari_gemscape2.path_trace import densify

    return densify(np.column_stack(fn(np.linspace(0, 1, n))), 0.25)


def _band(curves, shape=(160, 200), r=12):
    from scipy import ndimage as ndi

    m = np.zeros(shape, bool)
    for pts in curves:
        q = np.round(pts).astype(int)
        ok = (q >= 0).all(1) & (q[:, 0] < shape[0]) & (q[:, 1] < shape[1])
        m[q[ok, 0], q[ok, 1]] = True
    return ndi.binary_dilation(m, iterations=r)


def _trace(image, labels, **settings):
    regions = Regions(table={int(v): Region(f"r{int(v)}") for v in np.unique(labels) if v})
    record = []
    net = path1d.fit_path_network(path1d.enhance_path_image(image), labels.astype(np.uint16), regions,
                                  path1d.PathSettings(**settings), bridge_record=record)
    return net, record


def _distance_to(points_xy, truth_yx):
    from scipy.spatial import cKDTree

    d, _ = cKDTree(truth_yx[:, ::-1]).query(points_xy)
    return d


def test_fit_gaussians_matches_the_truth():
    from napari_gemscape2.path_trace import fit_gaussians

    rng = np.random.default_rng(1)
    u = np.arange(-6, 6.01, 0.5)
    c_true = rng.uniform(-3, 3, 200)
    y = 60 * np.exp(-0.5 * ((u[None] - c_true[:, None]) / 1.8) ** 2) + 100 + rng.normal(0, 3, (200, len(u)))
    c, s, snr = fit_gaussians(u, y, 6.0)
    assert np.all(snr > 4)
    assert np.sqrt(np.mean((c - c_true) ** 2)) < 0.15
    assert np.median(s) == pytest.approx(1.8, abs=0.15)


def test_the_skeleton_tracer_is_sub_pixel_and_follows_a_u_turn():
    u_turn = _dense(lambda t: (80 + 55 * np.cos(1.6 * np.pi * t), 100 + 55 * np.sin(1.6 * np.pi * t)))
    image = _render([(u_turn, 80.0, 1.8)])
    labels = _band([u_turn]).astype(np.uint16)
    net, _ = _trace(image, labels)
    assert len(net) == 1  # the whole U in one segment
    seg = net.segments[0]
    true_length = float(np.sum(np.hypot(*np.diff(u_turn, axis=0).T)))
    assert seg.length_px == pytest.approx(true_length, rel=0.08)
    # Sub-pixel along its length (the last few px at each tip run on into the blurred end of the dendrite).
    inner = (seg.s > 8) & (seg.s < seg.length_px - 8)
    d = _distance_to(seg.points[inner], u_turn)
    assert np.sqrt(np.mean(d**2)) < 0.4
    assert np.nanmedian(seg.width_px) == pytest.approx(2.3548 * 1.8, rel=0.25)
    # The centre line cannot follow it.
    old, _ = _trace(image, labels, tracer="centerline")
    covered = _distance_to(np.vstack([s.points for s in old.segments]), u_turn) < 2 if old.segments else []
    assert old.total_length_px < 0.7 * true_length or np.mean(covered) < 0.7


def test_a_primary_stays_whole_through_its_branch_point():
    primary = _dense(lambda t: (90 + 10 * np.sin(2 * t), 10 + 180 * t))
    junction = primary[len(primary) // 2]
    branch = _dense(lambda t: (junction[0] - 75 * t, junction[1] + 4 * t))
    image = _render([(primary, 80.0, 1.8), (branch, 60.0, 1.5)])
    labels = _band([primary, branch]).astype(np.uint16)
    net, _ = _trace(image, labels)
    lengths = sorted(seg.length_px for seg in net.segments)
    assert len(net) == 2
    assert lengths[-1] == pytest.approx(180, rel=0.1) and lengths[0] == pytest.approx(75, rel=0.2)
    (j,) = net.junctions
    assert np.hypot(j.x - junction[1], j.y - junction[0]) < 4
    assert sorted(j.segment_ids) == sorted(seg.segment_id for seg in net.segments)


def test_a_short_straight_gap_is_bridged_and_shown():
    line_ = _dense(lambda t: (80 + 0 * t, 10 + 180 * t))
    amp = np.where(np.abs(line_[:, 1] - 100) < 12, 0.0, 80.0)  # a 24 px break in the middle
    image = _render([(line_, amp, 1.8)])
    labels = _band([line_]).astype(np.uint16)
    net, record = _trace(image, labels)
    assert len(net) == 1 and net.n_bridges == 1
    assert 15 < net.bridged_px < 40
    on_bridge = net.segments[0].points[net.segments[0].bridged]
    assert np.all(np.abs(on_bridge[:, 0] - 100) < 20)
    assert any(c.get("used") for c in record)
    # Bridging off: two pieces.
    off, _ = _trace(image, labels, max_bridge_px=0)
    assert len(off) == 2 and off.n_bridges == 0


def test_long_gaps_and_side_jumps_are_not_bridged():
    # A gap longer than the limit, along one line.
    line_ = _dense(lambda t: (80 + 0 * t, 5 + 190 * t))
    amp = np.where(np.abs(line_[:, 1] - 100) < 40, 0.0, 80.0)  # 80 px
    image = _render([(line_, amp, 1.8)])
    net, record = _trace(image, _band([line_]).astype(np.uint16))
    assert len(net) == 2 and net.n_bridges == 0
    assert not any(c.get("used") for c in record)
    # Two parallel dendrites 30 px apart painted as one region, the paint joining them at one end: the short
    # route across turns 90 deg off both, so it is refused.
    upper = _dense(lambda t: (50 + 0 * t, 20 + 160 * t))
    lower = _dense(lambda t: (80 + 0 * t, 20 + 160 * t))
    rung = _dense(lambda t: (50 + 30 * t, 22 + 0 * t))
    image = _render([(upper, 80.0, 1.8), (lower, 80.0, 1.8)])
    net, record = _trace(image, _band([upper, lower, rung], r=8).astype(np.uint16))
    assert net.n_bridges == 0 and len(net) == 2
    assert record and all(c["length"] < 60 for c in record) and not any(c["ok"] for c in record)


def test_skeleton_splines_round_trip_with_bridges_widths_and_junctions(tmp_path):
    primary = _dense(lambda t: (90 + 0 * t, 10 + 180 * t))
    amp = np.where(np.abs(primary[:, 1] - 150) < 8, 0.0, 80.0)
    junction = primary[len(primary) // 2]
    branch = _dense(lambda t: (junction[0] - 70 * t, junction[1] + 0 * t))
    image = _render([(primary, amp, 1.8), (branch, 60.0, 1.5)])
    net, _ = _trace(image, _band([primary, branch]).astype(np.uint16))
    assert net.n_bridges == 1 and len(net.junctions) == 1
    path = tmp_path / "splines.h5"
    path1d.write_splines(path, net)
    back = path1d.read_splines(path)
    assert back.settings.tracer == "skeleton"
    for a, b in zip(back.segments, net.segments):
        np.testing.assert_array_equal(a.bridged, b.bridged)
        np.testing.assert_allclose(a.width_px, b.width_px)
    assert [(j.segment_ids, j.region) for j in back.junctions] == [(j.segment_ids, j.region) for j in net.junctions]
    assert back.within([1]).junctions and not back.within([2]).junctions
    record = net.record(0.065)
    assert record["bridged_px"] > 0 and record["n_junctions"] == 1
    fig = path1d.splines_figure(net, None, None, "check")
    assert "bridged" in fig.axes[2].get_title()


def test_the_regions_panel_switches_tracer(qtbot):
    from napari_gemscape2.widgets.regions_panel import RegionsPanel

    panel = RegionsPanel()
    qtbot.addWidget(panel)
    panel.show()
    panel.use_1d.setChecked(True)
    assert panel.path_settings().tracer == "skeleton"
    assert panel.bridge_box.isVisible() and not panel.smoothing_box.isVisible()
    changed = []
    panel.pathSettingsChanged.connect(lambda: changed.append(True))
    panel.bridge_box.setValue(25)
    panel.tracer_box.setCurrentIndex(panel.tracer_box.findData("centerline"))
    assert changed
    settings = panel.path_settings()
    assert settings.tracer == "centerline" and settings.max_bridge_px == 25
    assert panel.smoothing_box.isVisible() and not panel.bridge_box.isVisible()
    panel.set_path_settings(path1d.PathSettings())
    assert panel.path_settings().tracer == "skeleton" and panel.bridge_box.value() == 60


def test_projection_gives_arc_length_and_distance():
    net = _straight()
    tracks = pl.DataFrame({
        "track_id": [1, 1, 1, 2, 2], "frame": [0, 1, 2, 0, 1],
        "x": [20.0, 21.5, 23.25, 60.0, 60.0], "y": [41.0, 39.0, 40.0, 40.0, 43.0],
        "se_x": [0.2] * 5, "se_y": [0.4] * 5, "region": [1] * 5,
    })
    out = path1d.project_tracks(tracks, net)
    np.testing.assert_allclose(out["path_s_local_px"].to_numpy(), [10.0, 11.5, 13.25, 50.0, 50.0])
    np.testing.assert_allclose(out["path_dist_px"].to_numpy(), [1.0, 1.0, 0.0, 0.0, 3.0])
    # Across it, the same offsets signed: one side positive, the other negative.
    np.testing.assert_allclose(out["path_n_px"].to_numpy(), [1.0, -1.0, 0.0, 0.0, 3.0])
    # Along a horizontal path the SD along it is se_x, and across it se_y.
    np.testing.assert_allclose(out["path_se_px"].to_numpy(), 0.2)
    np.testing.assert_allclose(out["path_ne_px"].to_numpy(), 0.4)
    steps = path1d.tracks_1d_table(out, 0.1)
    assert steps.filter(pl.col("track_id") == 1)["path_ds_px"].to_list()[1:] == pytest.approx([1.5, 1.75])


def test_a_track_outside_every_painted_region_has_no_path():
    out = path1d.project_tracks(pl.DataFrame({
        "track_id": [1, 1], "frame": [0, 1], "x": [20.0, 21.0], "y": [40.0, 40.0],
        "se_x": [0.2, 0.2], "se_y": [0.2, 0.2], "region": [2, 2],
    }), path1d.PathNetwork([path1d.PathSegment(0, np.linspace(0, 50, 20), np.full(20, 40.0), region=1),
                            path1d.PathSegment(1, np.linspace(0, 50, 20), np.full(20, 60.0), region=3)]))
    assert out["path_s_px"].null_count() == 2


def _brownian_1d(n_tracks, n_frames, D, dt, sigma, seed=0):
    """Tracks diffusing along the straight path of `_straight` (px = 0.1 um), with localization noise."""
    rng = np.random.default_rng(seed)
    px = 0.1
    rows = []
    for tid in range(n_tracks):
        s = 30 + np.cumsum(rng.normal(0, np.sqrt(2 * D * dt), n_frames)) / px
        obs = s + rng.normal(0, sigma / px, n_frames)
        y = 40 + rng.normal(0, 2.0, n_frames)  # off-path wobble the 1D analysis must ignore
        for f in range(n_frames):
            rows.append((tid, f, 10 + obs[f], y[f], sigma / px, 3 * sigma / px))
    tracks = pl.DataFrame(rows, schema=["track_id", "frame", "x", "y", "se_x", "se_y"], orient="row")
    return path1d.project_tracks(tracks, _straight()), px


def test_the_1d_table_gives_the_exact_1d_likelihood():
    tracks, px = _brownian_1d(5, 40, D=0.5, dt=0.03, sigma=0.03)
    dk = tracks_to_diffusionkit_df(tracks, px, 0.03)
    assert path1d.is_1d_table(dk)
    D = np.exp(posterior_options().u_D())
    xy = dk.sort("track_id", "frame").select("x_um", "y_um").to_numpy().reshape(5, 40, 2)
    sd = dk.sort("track_id", "frame").select("sigma_x_um", "sigma_y_um").to_numpy().reshape(5, 40, 2)
    both = brownian_loglik_batch(xy, sd, 0.03, 0.01, D)
    # The 1D likelihood: the same recursion on the path axis alone (its x axis paired with itself, halved).
    one = brownian_loglik_batch(xy[..., [0, 0]], sd[..., [0, 0]], 0.03, 0.01, D) / 2
    diff = both - one
    # The uninformative axis adds a constant per track, nothing that depends on D.
    assert np.ptp(diff, axis=1).max() < 1e-6


def test_1d_posteriors_msd_and_floors_recover_D():
    D_true, dt = 0.4, 0.03
    tracks, px = _brownian_1d(60, 60, D=D_true, dt=dt, sigma=0.02, seed=3)
    dk = tracks_to_diffusionkit_df(tracks, px, dt)
    analysis = analyze_posteriors(dk, Acquisition(dt_s=dt, exposure_s=0.0), posterior_options(), threads=1)
    ok = analysis.fits.filter(pl.col("posterior_status") == "ok")
    assert np.median(ok["D_mean_um2_s"].to_numpy()) == pytest.approx(D_true, rel=0.25)
    # The floor is the path axis's: sigma^2 / dt.
    assert np.median(ok["D_floor_um2_s"].to_numpy()) == pytest.approx(0.02**2 / dt, rel=1e-6)
    msd = msd_track_table(msd_fits_blur_free(dk, dt, 3, MSDWindow()))
    assert np.nanmedian(msd["D_msd_um2_s"].to_numpy()) == pytest.approx(D_true, rel=0.3)


def test_the_msd_along_and_across_the_path():
    from napari_gemscape2.diffusion import along_across_ensembles, along_across_track_panels, ensemble_msd_panels
    from napari_gemscape2.joint_plot import plot_msd_along_across

    # Free along the path (D 0.4); across it, an even 0.2 um wobble about the spline that never spreads.
    D_true, dt = 0.4, 0.03
    tracks, px = _brownian_1d(80, 50, D=D_true, dt=dt, sigma=0.02, seed=3)
    dk = tracks_to_diffusionkit_df(tracks, px, dt)
    assert {"n_um", "sigma_n_um"} <= set(dk.columns)
    across_table = path1d.across_view(dk)
    assert path1d.is_1d_table(across_table)
    np.testing.assert_allclose(across_table["sigma_x_um"].to_numpy(), 0.06)  # se_y: across a horizontal path
    along_ens, across_ens = along_across_ensembles(dk, dt, {"all": None}, 5, 10, n_boot=30)
    along, across = (ensemble_msd_panels(e, 3, "provided", alpha_points=10, dims=1)[0] for e in (along_ens, across_ens))
    assert along["linear"]["D_um2_s"] == pytest.approx(D_true, rel=0.15)
    assert along["power_law"]["alpha"] == pytest.approx(1.0, abs=0.1)
    # Across: flat at twice the wobble's variance, alpha about 0.
    np.testing.assert_allclose(across["msd_um2"], 2 * 0.2**2, rtol=0.1)
    assert abs(across["power_law"]["alpha"]) < 0.1
    pair = along_across_track_panels(dk, dt, 4, 5, MSDWindow())
    assert pair[0]["name"] == "track 4 (along the path)" and pair[1]["name"] == "track 4 (across the path)"
    for rows in ([(along, across)], [pair]):
        figure = plot_msd_along_across(rows)
        assert len(figure.axes) == 2
        assert "across, last 3 lags" in figure.axes[1].texts[0].get_text()
    # Tracks projected before the offset across was kept: no across view, nothing to plot.
    old = tracks_to_diffusionkit_df(tracks.drop(*path1d.ACROSS_COLUMNS), px, dt)
    assert path1d.is_1d_table(old) and path1d.across_view(old) is None
    assert along_across_ensembles(old, dt, {"all": None}, 5, 10) is None


def test_a_bundle_saved_before_the_across_offset_still_loads(bundle_1d, tmp_path):
    import shutil

    from napari_gemscape2.results import load_result

    _root, bundle, _extra = bundle_1d
    old = tmp_path / "old"
    shutil.copytree(bundle, old)
    table = pl.read_parquet(old / path1d.TRACKS_1D_FILENAME)
    assert {"path_n_px", "path_n_um", "path_ne_px"} <= set(table.columns)
    table.drop([c for c in table.columns if c.startswith(("path_n_", "path_ne_"))]).write_parquet(
        old / path1d.TRACKS_1D_FILENAME
    )
    _p, tracks, _m, _l, _r = load_result(old)
    assert path1d.has_path_columns(tracks) and not path1d.has_across_columns(tracks)
    assert path1d.tracks_1d_table(tracks).height == tracks.height


def test_kymograph_shows_a_spot_on_the_path():
    net = _straight()
    movie = np.zeros((3, 80, 130))
    movie[1, 41, 60] = 10.0  # 1 px off the spline, inside the 5 px band
    kymo = path1d.segment_kymograph(movie, net.segments[0], band_px=5)
    assert kymo.shape == (3, 101)
    assert kymo[1].argmax() == 50 and kymo[1].max() == pytest.approx(10.0)
    assert kymo[0].max() == 0
    # Centre line only: the spot is missed.
    assert path1d.segment_kymograph(movie, net.segments[0], band_px=1)[1].max() == 0


def test_the_path_image_is_found_by_name(tmp_path):
    for name in ("worm3_dendrite_0001.nd2", "worm3_dendrite_red.nd2", "worm4_dendrite_red.nd2", "other.tif"):
        (tmp_path / name).write_bytes(b"")
    assert path1d.find_matching_path_image(tmp_path / "worm3_dendrite_0001.nd2").name == "worm3_dendrite_red.nd2"
    assert path1d.find_matching_path_image(tmp_path / "other.tif") is None


# --- a whole 1D run: batch detect+track along the path, then the analysis -------------------------

PX, DT, EXPOSURE, T = 0.1, 0.03, 0.01, 40


def _movie_along_arc(path, seed=1, n=10, D=0.3):
    """Spots diffusing along `_arc` (with a little sideways jitter), saved with its calibration."""
    import tifffile

    rng = np.random.default_rng(seed)
    x_arc, y_arc, _ = _arc(2000)
    s_arc = np.r_[0, np.cumsum(np.hypot(np.diff(x_arc), np.diff(y_arc)))]
    s = rng.uniform(15, s_arc[-1] - 15, n)
    yy, xx = np.mgrid[:H, :W]
    img = np.full((T, H, W), 100.0)
    for t in range(T):
        s = np.clip(s + rng.normal(0, np.sqrt(2 * D * DT) / PX, n), 5, s_arc[-1] - 5)
        for si in s:
            x, y = np.interp(si, s_arc, x_arc), np.interp(si, s_arc, y_arc) + rng.normal(0, 0.2)
            img[t] += 400 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.3**2))
    tifffile.imwrite(path, rng.poisson(img).astype(np.uint16), ome=True, metadata={
        "axes": "TYX", "PhysicalSizeX": PX, "PhysicalSizeXUnit": "µm", "PhysicalSizeY": PX,
        "PhysicalSizeYUnit": "µm", "TimeIncrement": DT, "TimeIncrementUnit": "s",
        "Plane": {"ExposureTime": [EXPOSURE] * T, "ExposureTimeUnit": ["s"] * T},
    })


@pytest.fixture(scope="module")
def bundle_1d(tmp_path_factory):
    import tifffile

    from napari_gemscape2.batch import detect_track_bundle
    from napari_gemscape2.pipeline import DetectTrackParams
    from napari_gemscape2.results import save_mask

    root = tmp_path_factory.mktemp("data1d")
    _movie_along_arc(root / "worm1_dendrite.ome.tif")
    tifffile.imwrite(root / "worm1_dendrite_red.tif", _path_image().astype(np.uint16))
    mask_dir = root / "results" / "worm1_dendrite.ome"
    save_mask(mask_dir, *_painted())
    settings = path1d.PathSettings(gap_threshold_px=2.0)
    params = DetectTrackParams(sigma=1.3, search_radius=4.0, min_track_length=3,
                               camera_kwargs=dict(offset=100.0, gain=1.0), path_1d=settings.record())
    # No path.json: the path image is found by name.
    extra = detect_track_bundle(root / "worm1_dendrite.ome.tif", mask_dir, params, packages={})
    return root, mask_dir, extra


def test_a_1d_run_saves_raw_tracks_projection_splines_and_kymographs(bundle_1d):
    from napari_gemscape2.results import load_manifest, load_result

    _root, bundle, extra = bundle_1d
    assert extra["n_tracks"] > 0 and extra["path_1d"]["n_segments"] >= 1
    raw = pl.read_parquet(bundle / "tracks.parquet")
    assert not any(c.startswith("path_") for c in raw.columns)  # the raw 2D tracks
    one = pl.read_parquet(bundle / path1d.TRACKS_1D_FILENAME)
    assert {"path_s_px", "path_s_um", "path_ds_px", "path_dist_px"} <= set(one.columns)
    assert one.height == raw.height
    # On the dendrite: the spots are within a pixel or two of the spline.
    assert one["path_dist_px"].median() < 1.5
    _p, tracks, manifest, _l, _r = load_result(bundle)
    assert path1d.has_path_columns(tracks)
    assert load_manifest(bundle)["params"]["path_1d"]["settings"]["gap_threshold_px"] == 2.0
    index = pl.read_csv(bundle / path1d.KYMOGRAPH_INDEX_FILENAME)
    kymos = path1d.read_kymographs(bundle)
    assert set(kymos) == set(index["segment_id"].to_list())
    assert all(k.shape[0] == T for k in kymos.values())
    assert (bundle / path1d.SPLINES_FILENAME).exists() and (bundle / path1d.SPLINES_PLOT_FILENAME).exists()


def test_the_analysis_of_a_1d_bundle_is_1d(bundle_1d):
    from napari_gemscape2.diffusion_batch import DiffusionSettings, analyze_bundle
    from napari_gemscape2.results import load_diffusion_summary, load_tracks_summary

    _root, bundle, _extra = bundle_1d
    report = analyze_bundle(bundle, DiffusionSettings(alpha_D_tau_ref_s=0.06, spatial=True, spatial_shuffles=19))
    assert report.n_fitted > 0
    table = load_tracks_summary(bundle)
    assert "path_s_um" in table.columns and "path_dist_px_mean" in table.columns
    ok = table.filter(pl.col("posterior_status") == "ok")
    # The 1D floors: the SD along the path alone, not the uninformative axis's.
    assert ok["D_floor_um2_s"].max() < 1.0 and ok["D_ref_floor_um2_s"].max() < 1.0
    assert np.median(ok["D_mean_um2_s"].to_numpy()) == pytest.approx(0.3, rel=0.5)
    summary = load_diffusion_summary(bundle)
    assert summary["spatial"]


def test_a_regions_arc_length_does_not_depend_on_the_other_regions(network):
    whole = path1d.PathNetwork(network.segments + [path1d.PathSegment(
        99, network.segments[0].x + 50, network.segments[0].y, 7, "other", 0, 0.0)])
    whole.segments.insert(0, whole.segments.pop())  # the other region's segment laid out first
    whole.place()
    mine = whole.within({network.segments[0].region})
    assert [seg.segment_id for seg in mine.segments] == [seg.segment_id for seg in network.segments]
    assert mine.segments[0].s0 == 0.0 and whole.segments[1].s0 > 0  # the movie's own is left as it was


def test_an_analysis_from_either_spline_layout_is_still_the_bundles(bundle_1d, tmp_path):
    """A region's bundle once saved with the movie-wide arc-length offsets (`PathNetwork.within` kept them)
    -- its tracks tens of µm along from where its own spline starts -- is read back laid out from zero, and
    an analysis fitted on either layout is restored; re-tracked tracks are not."""
    import json
    import shutil

    from napari_gemscape2.diffusion import tracks_fingerprint
    from napari_gemscape2.diffusion_batch import (
        DiffusionSettings,
        analysis_is_current,
        analyze_bundle,
        bundle_track_table,
        settings_from_summary,
    )
    from napari_gemscape2.pooling import analysis_problem, load_pooled_bundle
    from napari_gemscape2.results import load_diffusion_summary, load_result, load_tracks_summary

    _root, bundle, _extra = bundle_1d
    work = tmp_path / "region" / bundle.name
    shutil.copytree(bundle, work)
    settings = DiffusionSettings()
    analyze_bundle(work, settings)  # fitted on its own layout, from zero
    settings = DiffusionSettings(**settings_from_summary(load_diffusion_summary(work)))  # as a template's
    _p, before, _m, _l, regions = load_result(work)

    # Re-saved at movie-wide offsets, the old way.
    shifted = path1d.read_splines(work / path1d.SPLINES_FILENAME)
    for seg in shifted.segments:
        seg.s0 += 1234.5
    path1d.write_splines(work / path1d.SPLINES_FILENAME, shifted)
    on_disk = path1d.lay_out_tracks(before, shifted)
    path1d.tracks_1d_table(on_disk, PX).write_parquet(work / path1d.TRACKS_1D_FILENAME)
    assert pl.read_parquet(work / path1d.TRACKS_1D_FILENAME)["path_s_px"].min() > 1234

    # Read back from zero, bit for bit: the analysis fitted then is the bundle's.
    _p, after, _m, _l, _r = load_result(work)
    assert after["path_s_px"].equals(before["path_s_px"])
    assert analysis_problem(work) == "" and load_pooled_bundle(work).analysis.fitted_ids.size
    assert analysis_is_current(work, settings)

    # An analysis fitted on the movie-wide layout (what the old offsets gave it) is the bundle's too.
    summary_path = work / "diffusion_summary.json"
    summary = json.loads(summary_path.read_text())
    fit_ids = load_tracks_summary(work).filter(pl.col("posterior_status").is_not_null())["track_id"]
    wide = tracks_to_diffusionkit_df(bundle_track_table(on_disk, PX, DT, regions), PX, DT)
    summary["tracks_sha256"] = tracks_fingerprint(wide.filter(pl.col("track_id").is_in(fit_ids.implode())))
    summary_path.write_text(json.dumps(summary))
    assert analysis_problem(work) == "" and load_pooled_bundle(work).analysis.fitted_ids.size

    # Re-tracked since: a track gone. Stale, and said so before any pooling.
    raw = pl.read_parquet(work / "tracks.parquet")
    raw.filter(pl.col("track_id") != fit_ids[0]).write_parquet(work / "tracks.parquet")
    assert analysis_problem(work) == "tracks changed since its analysis was saved"
    with pytest.raises(ValueError, match="tracks differ"):
        load_pooled_bundle(work)


def test_an_analysis_at_the_movie_wide_offsets_of_the_movies_own_spline_is_the_bundles(bundle_1d, tmp_path):
    """A region's bundle analyzed while its tracks sat at the movie-wide offsets of the spline traced on the
    movie's whole mask (`results/<movie>/splines.h5`): the analysis is its own, as fitted on its own layout."""
    import json
    import shutil

    from napari_gemscape2.diffusion import tracks_fingerprint
    from napari_gemscape2.diffusion_batch import DiffusionSettings, analyze_bundle, bundle_track_table
    from napari_gemscape2.pooling import STALE_ANALYSIS, analysis_problem
    from napari_gemscape2.results import load_result, load_tracks_summary

    _root, bundle, _extra = bundle_1d
    results = tmp_path / "results"
    work = results / "secondary dendrite" / bundle.name
    shutil.copytree(bundle, work)
    analyze_bundle(work, DiffusionSettings())
    _p, tracks, _m, _l, regions = load_result(work)

    # The movie's own spline: another region's segment laid out before this one's.
    movie = path1d.read_splines(work / path1d.SPLINES_FILENAME)
    first = movie.segments[0]
    movie.segments.insert(0, path1d.PathSegment(-1, first.x, first.y + 30, 7, "other", 99, 0.0))
    movie.components.append(path1d.PathComponent(99, 7, "other", 10, "x", first.x, first.y, first.x, first.y, [-1]))
    movie.place()
    (results / bundle.name).mkdir()
    path1d.write_splines(results / bundle.name / path1d.SPLINES_FILENAME, movie)
    movie = path1d.read_splines(results / bundle.name / path1d.SPLINES_FILENAME)
    wide = path1d.lay_out_tracks(tracks, movie)
    assert (wide["path_s_px"] - tracks["path_s_px"]).min() > 100

    # Fitted on those offsets.
    summary_path = work / "diffusion_summary.json"
    summary = json.loads(summary_path.read_text())
    fit_ids = load_tracks_summary(work).filter(pl.col("posterior_status").is_not_null())["track_id"]
    table = tracks_to_diffusionkit_df(bundle_track_table(wide, PX, DT, regions), PX, DT)
    summary["tracks_sha256"] = tracks_fingerprint(table.filter(pl.col("track_id").is_in(fit_ids.implode())))
    summary_path.write_text(json.dumps(summary))
    assert analysis_problem(work) == ""
    # Without the movie's spline there is nothing to tell it from re-tracked tracks.
    (results / bundle.name / path1d.SPLINES_FILENAME).unlink()
    assert analysis_problem(work) == STALE_ANALYSIS


def test_reopening_a_regions_bundle_and_tracing_the_movies_spline_leaves_its_tracks_alone(network):
    """With one region's bundle open, the movie's spline traced again on the whole mask (other regions'
    segments laid out first) does not move its tracks along the path: nothing is re-projected or unsaved."""
    from types import SimpleNamespace

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    labels, regions = _painted()
    region = network.segments[0].region
    whole = path1d.PathNetwork([path1d.PathSegment(99, network.segments[0].x, network.segments[0].y + 30, 7,
                                                   "other", 0, 0.0), *network.segments])
    whole.place()
    assert whole.segment(network.segments[0].segment_id).s0 > 0
    x, y, _ = _arc()
    tracks = pl.DataFrame({"track_id": [1] * 20, "frame": list(range(20)), "x": x[100:120], "y": y[100:120],
                           "se_x": [0.1] * 20, "se_y": [0.1] * 20, "region": [region] * 20})
    saved = path1d.project_tracks(tracks, whole.within([region]))  # as its bundle has them
    session = SimpleNamespace(tracks_df=saved, labels=labels, regions=regions, path_network=None,
                              path_record=None, pixel_size_um=PX)
    fake = SimpleNamespace(_session=session)  # anything more it touched would be an AttributeError
    ExperimentListWidget._project_session(fake, whole)
    assert session.tracks_df is saved
    assert session.path_network.segments[0].s0 == 0.0


def test_1d_and_2d_bundles_are_not_pooled_together(bundle_1d, tmp_path):
    from napari_gemscape2.pooling import PoolSettings, load_pooled_bundle, run_pooling

    _root, bundle, _extra = bundle_1d
    one = load_pooled_bundle(bundle, sample="a")
    assert path1d.is_1d_table(one.tracks)
    import dataclasses

    two = load_pooled_bundle(bundle, sample="b")
    two = dataclasses.replace(two, result_id="other", tracks=two.tracks.with_columns(pl.lit(0.01).alias("sigma_y_um")))
    with pytest.raises(ValueError, match="1D"):
        run_pooling([one, two], PoolSettings())


# --- the widget: restrict to 1D, paint, detect, track, save; then the diffusion widget ------------


def test_restrict_to_1d_in_the_experiment_list(qtbot, tmp_path, monkeypatch):
    pytest.importorskip("pytestqt")
    import tifffile
    from napari.components import ViewerModel
    from napari.layers import Shapes

    from napari_gemscape2.results import load_manifest
    from napari_gemscape2.widgets import experiment_list as el

    _movie_along_arc(tmp_path / "worm2_dendrite.ome.tif", seed=4)
    red = tmp_path / "worm2_dendrite_red.tif"
    tifffile.imwrite(red, _path_image(seed=2).astype(np.uint16))
    asked = []

    def pick(_parent, _title, start, _filter):
        asked.append(start)
        return str(red), ""

    monkeypatch.setattr(el.QFileDialog, "getOpenFileName", staticmethod(pick))
    viewer = ViewerModel()
    widget = el.ExperimentListWidget(viewer)
    qtbot.addWidget(widget)
    params = widget.params_panel
    monkeypatch.setattr(params, "get_sigma", lambda: 1.3)
    monkeypatch.setattr(params, "get_camera_kwargs", lambda: dict(offset=100.0, gain=1.0))
    monkeypatch.setattr(params, "get_search_radius", lambda: 4.0)
    monkeypatch.setattr(params, "get_min_track_length", lambda: 3)
    widget.list_view.load_folder(tmp_path)
    item = next(i for i in widget.list_view.items() if i.entry.image_path.name.startswith("worm2_dendrite.ome"))
    # The path image is listed beside its movie, skipped.
    red_row = next(i for i in widget.list_view.items() if i.entry.image_path == red)
    assert red_row.entry.status is el.Status.SKIP and item.entry.status is el.Status.UNTOUCHED
    widget.list_view.setCurrentItem(item)
    qtbot.waitUntil(lambda: widget._loaded is not None and widget._loaded[0] is item, timeout=30000)

    panel = params.regions_panel
    panel.use_1d.setChecked(True)
    # The dialog opened on the movie's red namesake, and 1D switched regions on.
    assert asked == [str(red)] and panel.get_use_mask()
    assert widget._regions_layer is not None
    qtbot.waitUntil(lambda: widget._path_enhancement is not None, timeout=30000)
    assert any(layer.name.startswith("path:") for layer in viewer.layers)

    layer = widget._regions_layer
    assert layer.name == "dendrite"
    labels, _regions = _painted()
    layer.data = labels  # its region takes the layer's name
    # Painting saves the mask but does not trace: the spline waits for "Fit".
    widget._autosave_regions(item)
    assert widget._path_network is None
    assert not (item.entry.result_dir / path1d.SPLINES_FILENAME).exists()
    assert "Fit" in panel.path_status.text()
    panel.fit_button.click()
    assert widget._path_network is not None and len(widget._path_network) >= 1
    assert (item.entry.result_dir / path1d.SPLINES_FILENAME).exists()
    assert path1d.load_movie_path(item.entry.result_dir)["path_image"] == red.resolve()
    splines = next(layer for layer in viewer.layers if isinstance(layer, Shapes) and layer.name == "splines")
    assert len(splines.data) >= len(widget._path_network) and splines.visible and splines.opacity == 1.0
    # Editing again dims it as out of date; "Fit" shows it again, even if it was hidden.
    widget._autosave_regions(item)
    assert splines.opacity < 1.0 and "Fit" in panel.path_status.text()
    splines.visible = False
    panel.fit_button.click()
    assert splines.visible and splines.opacity == 1.0 and "segment" in panel.path_status.text()

    widget._run_detect_step()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=60000)
    assert widget._session.points_df.height > 0
    widget._run_track_step()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=60000)
    session = widget._session
    assert path1d.has_path_columns(session.tracks_df)
    assert "along the path (1D)" in params._tracking.status.text() if hasattr(params, "_tracking") and hasattr(
        params._tracking, "status") else True
    assert widget._save_result()
    bundle = item.entry.result_dir.parent / "dendrite" / item.entry.result_dir.name
    assert (bundle / path1d.TRACKS_1D_FILENAME).exists() and (bundle / path1d.KYMOGRAPH_INDEX_FILENAME).exists()
    assert load_manifest(bundle)["params"]["path_1d"]["n_segments"] == len(widget._path_network)

    from napari_gemscape2.widgets.diffusion_panel import DiffusionAnalysisWidget

    diffusion = DiffusionAnalysisWidget(viewer)
    qtbot.addWidget(diffusion)
    qtbot.waitUntil(lambda: diffusion._diffkit_tracks is not None, timeout=10000)
    assert path1d.is_1d_table(diffusion._diffkit_tracks)
    assert diffusion._kymograph_tab._show_button.isEnabled()
    movie = diffusion._kymograph_tab._movie()
    assert movie is not None and movie.ndim == 3

    # The MSD tab's along / across plot: the ensemble on a worker, then the selected track.
    msd_tab = diffusion._msd_tab
    assert not msd_tab._along_across_button.isHidden() and msd_tab._along_across_button.isEnabled()
    msd_tab._along_across_button.click()
    window = msd_tab._along_across_window
    qtbot.waitUntil(lambda: window._ens is not None or "no " in window._status.text(), timeout=60000)
    assert window._ens is not None, window._status.text()
    assert window._canvas is not None
    diffusion._current_track_id = int(diffusion._diffkit_tracks["track_id"].mode()[0])
    window._source.setCurrentIndex(1)
    assert not window._controls.max_lag.isEnabled()
    assert window._canvas.figure.axes[0].get_title(loc="left").startswith(
        f"track {diffusion._current_track_id} · "
    ) or (
        "too short" in window._status.text()
    )
    window.close()

    # Reopened: the bundle's path comes back, traced again, and nothing reads as unsaved.
    other = next(i for i in widget.list_view.items() if i is not item)
    widget.list_view.setCurrentItem(other)
    qtbot.waitUntil(lambda: widget._loaded is not None and widget._loaded[0] is other, timeout=30000)
    assert not panel.get_use_1d()
    widget.list_view.setCurrentItem(item)
    qtbot.waitUntil(lambda: widget._session is not None and widget._session_item is item, timeout=30000)
    qtbot.waitUntil(lambda: widget._path_network is not None, timeout=30000)
    assert panel.get_use_1d() and path1d.has_path_columns(widget._session.tracks_df)
    assert not item.entry.has_unsaved_session

    # Switching 1D off takes the tracks back to 2D and remembers the image.
    panel.use_1d.setChecked(False)
    assert not path1d.has_path_columns(widget._session.tracks_df)
    assert path1d.load_movie_path(item.entry.result_dir)["enabled"] is False


def test_a_1d_template_batches_movies_along_their_own_paths(qtbot, bundle_1d):
    pytest.importorskip("pytestqt")
    import tifffile
    from qtpy.QtCore import Qt

    from napari_gemscape2.results import save_mask
    from napari_gemscape2.widgets.batch_dialog import BatchDialog, run_batch_worker

    root, template, _extra = bundle_1d
    results = root / "results"
    # A second movie with its path and mask (its red image found by name), a third with neither.
    _movie_along_arc(root / "worm5_dendrite.ome.tif", seed=7)
    tifffile.imwrite(root / "worm5_dendrite_red.tif", _path_image(seed=5).astype(np.uint16))
    save_mask(results / "worm5_dendrite.ome", *_painted())
    _movie_along_arc(root / "bare.ome.tif", seed=8)
    entries = [(root / f"{n}.ome.tif", results / f"{n}.ome", False) for n in ("worm1_dendrite", "worm5_dendrite", "bare")]
    dialog = BatchDialog(template, results, entries)
    qtbot.addWidget(dialog)
    rows = {dialog.file_list.item(i).data(Qt.ItemDataRole.UserRole).image_path.name: dialog.file_list.item(i)
            for i in range(dialog.file_list.count())}
    bare = rows["bare.ome.tif"].data(Qt.ItemDataRole.UserRole)
    # Within the template's "dendrite": unpainted comes first, then a path to trace.
    assert bare.outputs[0].blocked(True) in ("not painted", "no mask painted on its path")
    assert rows["worm5_dendrite.ome.tif"].checkState() == Qt.CheckState.Checked
    plan = dialog.plan()
    names = [job.image_path.name for job in plan.jobs]
    assert "worm5_dendrite.ome.tif" in names and "bare.ome.tif" not in names
    plan.jobs = [job for job in plan.jobs if job.image_path.name == "worm5_dendrite.ome.tif"]
    plan.diffusion = False

    class _Signal:
        def emit(self, *_args):
            pass

    class Emitter:
        job_started = progress = bundle_written = job_finished = _Signal()

    assert run_batch_worker(plan, threading.Event(), Emitter()).work()
    out = results / "dendrite" / "worm5_dendrite.ome"
    assert (out / path1d.TRACKS_1D_FILENAME).exists() and (out / path1d.KYMOGRAPH_DIRNAME).is_dir()


def test_a_saved_1d_bundle_reads_back_sound(bundle_1d, tmp_path):
    """Every file a real 1D detect-track run and its analysis write passes `bundle_check`, and none is left
    half-written."""
    import shutil

    from napari_gemscape2.bundle_check import check_bundle
    from napari_gemscape2.diffusion_batch import DiffusionSettings, analyze_bundle

    _root, bundle, _extra = bundle_1d
    work = tmp_path / bundle.name
    shutil.copytree(bundle, work)
    analyze_bundle(work, DiffusionSettings())
    assert check_bundle(work) == []
    assert not [p for p in work.rglob("*") if "partial" in p.name or p.name.endswith(".tmp")]


# --- regions analyzed in 2D beside the path ------------------------------------------------


def _split_arc():
    """`_painted`'s arc cut in two: its left half "dendrite" (1D), its right half "soma", set to 2D."""
    labels, _regions = _painted()
    labels[:, W // 2:][labels[:, W // 2:] == 1] = 2
    return labels, Regions(table={1: Region("dendrite"), 2: Region("soma", two_d=True)})


def test_two_d_belongs_to_the_name_and_is_saved_only_where_set():
    from napari_gemscape2.regions import keep_classes
    from napari_gemscape2.results import same_mask

    regions = Regions(table={1: Region("dendrite"), 2: Region("soma"), 3: Region("soma")})
    assert regions.to_json() == {"regions": [{"label": 1, "class": "dendrite"}, {"label": 2, "class": "soma"},
                                             {"label": 3, "class": "soma"}]}
    regions.table[3].two_d = True  # one label of the name is enough
    assert regions.two_d_classes() == {"soma"} and regions.two_d_labels() == {2, 3}
    assert not regions.all_two_d()
    assert [row.get("two_d") for row in regions.to_json()["regions"]] == [None, True, True]
    back = Regions.from_json(regions.to_json())
    assert back.two_d_labels() == {2, 3}
    regions.set_two_d("soma", False)
    assert not regions.two_d_classes()
    regions.set_two_d("soma", True)
    labels = np.array([[1, 2, 3]], dtype=np.uint16)
    kept_labels, kept = keep_classes(labels, regions, ["soma"])
    assert kept.all_two_d()
    # Switching a region between 1D and 2D changes the mask its results were made with.
    assert not same_mask((labels, regions), (labels, Regions(table={1: Region("dendrite"), 2: Region("soma"),
                                                                     3: Region("soma")})))


def test_a_2d_region_is_not_traced_and_its_tracks_are_not_projected():
    labels, regions = _split_arc()
    enhancement = path1d.enhance_path_image(_path_image())
    net = path1d.fit_path_network(enhancement, labels, regions, path1d.PathSettings(gap_threshold_px=2.0))
    assert len(net) >= 1 and {seg.region for seg in net.segments} == {1}
    tracks = pl.DataFrame({
        "track_id": [1, 1, 2, 2], "frame": [0, 1, 0, 1],
        "x": [30.0, 31.0, 120.0, 121.0], "y": [55.0, 56.0, 60.0, 60.0],
        "se_x": [0.2] * 4, "se_y": [0.2] * 4, "region": [1, 1, 2, 2],
    })
    out = path1d.project_tracks(tracks, net, regions)
    assert out.filter(pl.col("region") == 1)["path_s_px"].null_count() == 0
    # The network's only region would otherwise take every track on.
    assert out.filter(pl.col("region") == 2)["path_s_px"].null_count() == 2
    assert path1d.project_tracks(tracks, net).filter(pl.col("region") == 2)["path_s_px"].null_count() == 0
    # Tracks in 2D regions alone: a 2D table, without the path columns.
    alone = path1d.project_tracks(tracks.filter(pl.col("region") == 2), net, regions)
    assert not path1d.has_path_columns(alone)


def test_the_regions_panel_sets_1d_or_2d_per_name(qtbot):
    from napari.layers import Labels

    from napari_gemscape2.widgets.regions_panel import RegionsPanel, layer_regions

    panel = RegionsPanel()
    qtbot.addWidget(panel)
    panel.show()
    labels = np.zeros((20, 30), dtype=np.uint16)
    labels[2:5, 2:5], labels[8:12, 8:12], labels[14:18, 20:25] = 1, 2, 3
    layer = Labels(labels, name="regions")
    layer.metadata["regions"] = Regions(table={1: Region("dendrite"), 2: Region("soma"), 3: Region("soma")})
    panel.set_layer(layer)
    panel.use_mask.setChecked(True)
    assert panel.table.isColumnHidden(3)  # 1D or 2D means nothing in a 2D run
    panel.use_1d.setChecked(True)
    assert not panel.table.isColumnHidden(3)
    edited = []
    panel.regionsEdited.connect(lambda: edited.append(True))
    boxes = [panel.table.cellWidget(row, 3) for row in range(3)]
    assert [box.currentText() for box in boxes] == ["1D", "1D", "1D"]
    boxes[1].setCurrentIndex(boxes[1].findText("2D"))
    assert edited and [box.currentText() for box in boxes] == ["1D", "2D", "2D"]
    assert panel.regions().two_d_labels() == {2, 3}
    # Typed through a name in use on the way to one of its own, a row keeps its own choice.
    name_box = panel.table.cellWidget(1, 2)
    name_box.setCurrentText("dendrite")
    assert boxes[1].currentText() == "1D"
    name_box.setCurrentText("dendrite 2")
    assert boxes[1].currentText() == "2D"
    name_box.setCurrentText("soma")
    assert [box.currentText() for box in boxes] == ["1D", "2D", "2D"]
    # A row renamed to a name in use takes that name's choice.
    panel.table.cellWidget(0, 2).setCurrentText("soma")
    assert boxes[0].currentText() == "2D" and layer_regions(layer).all_two_d()


def test_a_2d_region_of_a_1d_template_is_run_in_2d(bundle_1d, tmp_path):
    import shutil

    from napari_gemscape2.batch import detect_track_bundle, detect_track_is_current
    from napari_gemscape2.pipeline import DetectTrackParams
    from napari_gemscape2.results import load_manifest, load_regions, save_mask

    root, _bundle, _extra = bundle_1d
    shutil.copy(root / "worm1_dendrite.ome.tif", tmp_path / "worm1_dendrite.ome.tif")
    shutil.copy(root / "worm1_dendrite_red.tif", tmp_path / "worm1_dendrite_red.tif")
    mask_dir = tmp_path / "results" / "worm1_dendrite.ome"
    save_mask(mask_dir, *_split_arc())
    params = DetectTrackParams(sigma=1.3, search_radius=4.0, min_track_length=3,
                               camera_kwargs=dict(offset=100.0, gain=1.0),
                               path_1d=path1d.PathSettings(gap_threshold_px=2.0).record())
    for region, one_d in (("dendrite", True), ("soma", False)):
        out = tmp_path / "results" / region / "worm1_dendrite.ome"
        extra = detect_track_bundle(tmp_path / "worm1_dendrite.ome.tif", out, params, packages={},
                                    region_classes=[region], mask_dir=mask_dir)
        assert extra["n_tracks"] > 0
        assert (extra["path_1d"] is not None) is one_d
        assert (out / path1d.TRACKS_1D_FILENAME).exists() is one_d
        assert (out / path1d.SPLINES_FILENAME).exists() is one_d
        assert detect_track_is_current(out, params, [region], mask_dir)
    soma = tmp_path / "results" / "soma" / "worm1_dendrite.ome"
    assert load_regions(soma)[1].all_two_d()
    assert load_manifest(soma)["params"]["path_1d"] is None
    # Switched back to 1D in the movie's mask, the soma's 2D results are out of date.
    labels, regions = _split_arc()
    regions.set_two_d("soma", False)
    save_mask(mask_dir, labels, regions)
    assert not detect_track_is_current(soma, params, ["soma"], mask_dir)


def test_1d_and_2d_regions_of_one_movie_in_the_experiment_list(qtbot, tmp_path, monkeypatch):
    pytest.importorskip("pytestqt")
    import tifffile
    from napari.components import ViewerModel

    from napari_gemscape2.results import load_manifest, load_regions
    from napari_gemscape2.widgets import experiment_list as el

    _movie_along_arc(tmp_path / "worm6_dendrite.ome.tif", seed=4)
    red = tmp_path / "worm6_dendrite_red.tif"
    tifffile.imwrite(red, _path_image(seed=2).astype(np.uint16))
    monkeypatch.setattr(el.QFileDialog, "getOpenFileName", staticmethod(lambda *_args: (str(red), "")))
    viewer = ViewerModel()
    widget = el.ExperimentListWidget(viewer)
    qtbot.addWidget(widget)
    params = widget.params_panel
    monkeypatch.setattr(params, "get_sigma", lambda: 1.3)
    monkeypatch.setattr(params, "get_camera_kwargs", lambda: dict(offset=100.0, gain=1.0))
    monkeypatch.setattr(params, "get_search_radius", lambda: 4.0)
    monkeypatch.setattr(params, "get_min_track_length", lambda: 3)
    widget.list_view.load_folder(tmp_path)
    item = next(i for i in widget.list_view.items() if i.entry.image_path.name.startswith("worm6_dendrite.ome"))
    widget.list_view.setCurrentItem(item)
    qtbot.waitUntil(lambda: widget._loaded is not None and widget._loaded[0] is item, timeout=30000)
    panel = params.regions_panel
    panel.use_1d.setChecked(True)
    qtbot.waitUntil(lambda: widget._path_enhancement is not None, timeout=30000)

    layer = widget._regions_layer
    labels, _regions = _split_arc()
    layer.data = labels
    panel.refresh(force=True)
    for row, label in enumerate(panel._shown_labels):
        panel.table.cellWidget(row, 2).setCurrentText({1: "dendrite", 2: "soma"}[label])
    soma_row = panel._shown_labels.index(2)
    box = panel.table.cellWidget(soma_row, 3)
    box.setCurrentIndex(box.findText("2D"))
    widget._autosave_regions(item)
    panel.fit_button.click()
    assert widget._path_network is not None and {seg.region for seg in widget._path_network.segments} == {1}
    assert "in 2D: soma" in panel.path_status.text()

    widget._run_detect_step()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=60000)
    widget._run_track_step()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=60000)
    tracks = widget._session.tracks_df
    assert path1d.has_path_columns(tracks)
    assert tracks.filter(pl.col("region") == 2)["path_s_px"].null_count() == tracks.filter(pl.col("region") == 2).height
    assert widget._save_result()
    root = item.entry.result_dir.parent
    dendrite, soma = (root / name / item.entry.result_dir.name for name in ("dendrite", "soma"))
    assert (dendrite / path1d.TRACKS_1D_FILENAME).exists() and (dendrite / path1d.SPLINES_FILENAME).exists()
    assert load_manifest(dendrite)["params"]["path_1d"] is not None
    assert not (soma / path1d.TRACKS_1D_FILENAME).exists() and not (soma / path1d.SPLINES_FILENAME).exists()
    assert not (soma / path1d.KYMOGRAPH_DIRNAME).exists()
    assert load_manifest(soma)["params"]["path_1d"] is None
    assert load_regions(soma)[1].all_two_d()
    assert pl.read_parquet(soma / "tracks.parquet").height > 0

    # All regions 2D: Detect and Track run in 2D, with nothing to trace. (Saving reopens the movie, its
    # path image thresholded again in the background.)
    qtbot.waitUntil(lambda: widget._path_enhancement is not None and widget._path_worker is None, timeout=30000)
    assert panel.get_use_1d() and panel.two_d_classes() == {"soma"}
    box = panel.table.cellWidget(panel._shown_labels.index(1), 3)
    box.setCurrentIndex(box.findText("2D"))
    widget._autosave_regions(item)
    panel.fit_button.click()
    assert "every region is set to 2D" in panel.path_status.text()
    widget._run_detect_step()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=60000)
    assert widget._session.points_df.height > 0
    widget._run_track_step()
    qtbot.waitUntil(lambda: widget._worker is None, timeout=60000)
    assert not path1d.has_path_columns(widget._session.tracks_df) and widget._session.path_network is None
