"""Tests of the HMD QA/QC module on synthetic decidecade-like spectra."""
import inspect
from types import SimpleNamespace

import fsspec
import matplotlib
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner

matplotlib.use("Agg")

from ecosound.core.measurement import Measurement
from ecosound.soundscape.cli_qaqc import qaqc
from ecosound.soundscape.hmd import HMD
from ecosound.soundscape.hmd_qaqc import (
    HMDQualityChecker, _QCEvent, _merge_nearby_events)

DAYS = 15
N = DAYS * 1440
START = np.datetime64("2024-01-01T00:00")
FREQS = np.r_[0.0, np.geomspace(10, 24000, 120)]


def make_psd(seed=0):
    """Quiet ocean: sloping spectrum, slow weather changes, passing ships."""
    rng = np.random.default_rng(seed)
    f = np.maximum(FREQS, 10)
    t = np.arange(N)
    weather = 4 * np.sin(2 * np.pi * t / (1440 * 4.3))
    psd = 90 - 15 * np.log10(f / 10) + weather[:, None]
    psd = psd + rng.normal(0, 1, (N, len(f)))
    for centre in rng.integers(100, N - 100, 25):
        ship = 25 * np.exp(-0.5 * ((t - centre) / 12) ** 2)
        psd += ship[:, None] * np.exp(-0.5 * (np.log10(f / 100) / 0.4) ** 2)
    return psd


def make_ds(psd):
    times = START + np.arange(N) * np.timedelta64(1, "m")
    return xr.Dataset({"psd": (("time", "frequency"), psd)},
                      coords={"time": times, "frequency": FREQS})


def run_qc(psd, keep=None, **kwargs):
    ds = make_ds(psd)
    if keep is not None:
        ds = ds.isel(time=keep)
    qc = HMDQualityChecker(SimpleNamespace(ds=ds), **kwargs)
    qc.run()
    return qc


def minutes(event):
    return ((event.start_time - pd.Timestamp(START)).total_seconds() / 60,
            (event.end_time - pd.Timestamp(START)).total_seconds() / 60)


def add_electronic(psd, start, stop):
    """Add a constant noise floor that is above ambient in every band."""
    out = psd.copy()
    rng = np.random.default_rng(1)
    floor = psd[start:stop].max(axis=0) + 10
    out[start:stop] = floor + rng.normal(0, 0.3, out[start:stop].shape)
    return out


def add_flow(psd, period_h, rng=None):
    """Add 100-minute low-frequency bursts every period_h, up to ~400 Hz."""
    out = psd.copy()
    centres = np.arange(200, N - 200, period_h * 60)
    if rng is not None:
        centres = np.sort(rng.integers(200, N - 200, len(centres)))
    burst = np.zeros(N, dtype=bool)
    for c in centres.astype(int):
        burst[c - 50:c + 50] = True
    out[burst] += np.clip(
        45 - 20 * np.log10(np.maximum(FREQS, 10) / 10), 0, None)
    return out, centres


def test_clean_data_has_no_events():
    # FREQS starts at 0 Hz, which used to crash the band integration
    for seed in range(3):
        assert run_qc(make_psd(seed)).merged_events == []


@pytest.mark.parametrize("start, stop", [(3000, 3100), (5000, 17000)])
def test_electronic_noise_is_found(start, stop):
    qc = run_qc(add_electronic(make_psd(), start, stop),
                run_t2=False, run_t3=False)
    assert [e.issue_type for e in qc.events] == ["electronic_noise"]
    a, b = minutes(qc.events[0])
    assert abs(a - start) <= 5 and abs(b - stop) <= 5
    assert qc.events[0].flag == 4


def test_gradual_broadband_rise_is_not_electronic_noise():
    psd = make_psd()
    psd += (20 * np.exp(-0.5 * ((np.arange(N) - 9000) / 900) ** 2))[:, None]
    qc = run_qc(psd, run_t2=False, run_t3=False)
    assert qc.events == []


def test_tidal_flow_noise_is_found():
    psd, centres = add_flow(make_psd(), 6.21)
    qc = run_qc(psd, run_t2=False, run_t3=False)
    assert {e.issue_type for e in qc.events} == {"flow_noise"}
    spans = [minutes(e) for e in qc.events]
    found = [any(a <= c <= b for a, b in spans) for c in centres]
    assert np.mean(found) > 0.9
    assert all(e.freq_min_hz == 10 and 100 <= e.freq_max_hz <= 2500
               for e in qc.events)


def test_tidal_noise_on_a_raised_background_is_found():
    # Neighbouring hours are loud at 10-13 Hz, so only higher bands stand out
    psd, centres = add_flow(make_psd(), 6.21)
    psd[9000:14000, FREQS < 13] = np.clip(
        psd[9000:14000, FREQS < 13], 118, 125)
    qc = run_qc(psd, run_t2=False, run_t3=False)
    spans = [minutes(e) for e in qc.events]
    late = [c for c in centres if 9100 < c < 13900]
    assert np.mean([any(a <= c <= b for a, b in spans) for c in late]) > 0.9


def test_low_reaching_tidal_noise_is_optional():
    psd = make_psd()
    low = np.zeros((N, len(FREQS)), dtype=bool)
    for c in np.arange(200, N - 200, 6.21 * 60).astype(int):
        low[c - 50:c + 50, FREQS < 40] = True
    psd = np.where(low, psd + 40, psd)
    options = dict(run_t2=False, run_t3=False)
    assert run_qc(psd, **options).events == []
    events = run_qc(psd, tidal_min_reach_hz=0, **options).events
    assert len(events) > 30
    assert all(e.freq_max_hz < 60 for e in events)


def test_flow_like_noise_unrelated_to_tide_is_ignored():
    psd, _ = add_flow(make_psd(), 6.21, np.random.default_rng(3))
    qc = run_qc(psd, run_t2=False, run_t3=False)
    assert qc.events == []


def test_missing_records_do_not_shift_events():
    psd = add_electronic(make_psd(), 9000, 10000)
    keep = np.r_[0:4000, 7000:N]
    qc = run_qc(psd, keep, run_t1=False, run_t2=False, run_t3=False)
    a, b = minutes(qc.events[0])
    assert len(qc.events) == 1
    assert abs(a - 9000) <= 5 and abs(b - 10000) <= 5


def test_only_same_issue_merges():
    def event(issue, start, stop):
        t0 = pd.Timestamp(START)
        return _QCEvent(
            start_time=t0 + pd.Timedelta(hours=start),
            end_time=t0 + pd.Timedelta(hours=stop), freq_min_hz=10,
            freq_max_hz=100, test_name=issue, issue_type=issue, flag=3,
            severity=1.0, severity_unit="", description="")
    merged = _merge_nearby_events(
        [event("a", 0, 2), event("a", 1, 3), event("b", 1, 2),
         event("a", 5, 6)])
    assert sorted(e.issue_type for e in merged) == ["a", "a", "b"]


def test_measurement_round_trip(tmp_path):
    psd = add_electronic(make_psd(), 3000, 3500)
    qc = run_qc(psd, run_t2=False, run_t3=False)
    path = str(tmp_path / "qc.nc")
    qc.to_measurement().to_netcdf(path)
    loaded = Measurement()
    loaded.from_netcdf(path)
    row = loaded.data.iloc[0]
    assert len(loaded.data) == 1
    assert row["label_class"] == "QCEvent"
    assert str(row["label_subclass"]) == "4"
    assert row["frequency_max"] > row["frequency_min"]


def test_clean_deployment_exports_empty_file(tmp_path):
    qc = run_qc(make_psd())
    path = str(tmp_path / "qc.nc")
    qc.summary()
    qc.to_measurement().to_netcdf(path)
    loaded = Measurement()
    loaded.from_netcdf(path)
    assert len(loaded.data) == 0
    qc.plot_overview(save_path=str(tmp_path / "qc.png"))
    assert (tmp_path / "qc.png").exists()


def test_extreme_period_does_not_make_good_data_look_flat():
    for offset in (-40, 100):
        psd = make_psd()
        psd[4000:6000] += offset
        for event in run_qc(psd, run_t3=False).events:
            start, end = minutes(event)
            assert start >= 3990 and end <= 6010, event


def test_stuck_sensor_is_found():
    psd = make_psd()
    psd[4000:6000] = psd[4000]
    events = run_qc(psd).merged_events
    assert [e.issue_type for e in events] == ["sensor_failure"]
    start, end = minutes(events[0])
    assert 3990 <= start < end <= 6010


@pytest.mark.parametrize("unit", ["timedelta", "seconds"])
def test_zero_effort_is_no_data(unit):
    psd = make_psd()
    psd[5000:6000] = 0.0  # a number, not NaN, where nothing was recorded
    effort = np.full(N, 60.0)
    effort[5000:6000] = 0.0
    if unit == "timedelta":
        effort = effort.astype("timedelta64[s]").astype("timedelta64[ns]")
    original = psd.copy()
    ds = make_ds(psd).assign(effort=("time", effort))
    qc = HMDQualityChecker(SimpleNamespace(ds=ds))
    qc.run()
    assert [(e.issue_type, minutes(e)) for e in qc.merged_events] == [
        ("no_data", (5000, 6000))]
    assert np.array_equal(ds.psd.values, original)


def test_gap_event_covers_only_missing_minutes():
    keep = np.r_[0:5000, 6000:N]
    events = run_qc(make_psd(), keep=keep).merged_events
    assert [(e.issue_type, minutes(e)) for e in events] == [
        ("data_gap", (5000, 6000))]
    assert events[0].severity == 1000 * 60


def test_time_order_does_not_matter():
    psd = add_electronic(make_psd(), 5000, 9000)
    shuffled = np.random.default_rng(0).permutation(N)
    assert run_qc(psd, keep=shuffled).merged_events == run_qc(psd).merged_events


def test_unsuitable_data_are_reported():
    psd = make_psd()
    with pytest.raises(ValueError, match="No HMD data"):
        run_qc(psd, freq_range=(30000, 40000))
    with pytest.warns(UserWarning, match="one spectrum per minute"):
        run_qc(psd, keep=slice(None, None, 10))
    ds = make_ds(psd).assign_coords(
        deployment=("time", np.where(np.arange(N) < 9000, "a", "b")))
    with pytest.warns(UserWarning, match="several deployments"):
        HMDQualityChecker(SimpleNamespace(ds=ds)).run()


def write_deployment(folder):
    folder.mkdir()
    ds = make_ds(add_electronic(make_psd(), 5000, 9000))
    ds.to_netcdf(folder / "deployment.nc", engine="h5netcdf")


def test_command_line(tmp_path):
    write_deployment(tmp_path / "nc")
    out = tmp_path / "out"
    cli = CliRunner()
    result = cli.invoke(qaqc, ["run", str(tmp_path / "nc"), "-o", str(out)],
                        catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert (out / "qc_overview.png").stat().st_size > 10000

    events = Measurement()
    events.from_netcdf(str(out / "qc_merged.nc"))
    assert "electronic_noise" in set(events.data["issue_type"])
    assert events.data["uuid"].nunique() == len(events.data) > 1

    for extra in ([], ["--hmd", str(tmp_path / "nc")]):
        png = tmp_path / f"plot{len(extra)}.png"
        result = cli.invoke(qaqc, ["plot", str(out / "qc_merged.nc"),
                                   "-o", str(png), *extra],
                            catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert png.stat().st_size > 10000


def test_command_line_input_errors(tmp_path):
    cli = CliRunner()
    result = cli.invoke(qaqc, ["run", str(tmp_path / "missing")])
    assert result.exit_code != 0 and "does not exist" in result.output
    result = cli.invoke(qaqc, ["run", "s3://bucket/folder"])
    assert result.exit_code != 0 and "-o" in result.output


def test_command_line_reads_urls(tmp_path):
    fs = fsspec.filesystem("memory")
    write_deployment(tmp_path / "nc")
    fs.put(str(tmp_path / "nc" / "deployment.nc"), "/bucket/a/deployment.nc")
    try:
        result = CliRunner().invoke(
            qaqc, ["run", "memory://bucket/a", "-o", str(tmp_path / "out"),
                   "--no-plot"], catch_exceptions=False)
    finally:
        fs.rm("/bucket", recursive=True)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "qc_merged.nc").exists()


def test_more_files_than_xarray_keeps_open(tmp_path):
    ds = make_ds(make_psd())
    for i in range(40):
        ds.isel(time=slice(i * 100, (i + 1) * 100)).to_netcdf(
            tmp_path / f"{i:03d}.nc", engine="h5netcdf")
    with xr.set_options(file_cache_maxsize=2):
        hmd = HMD(use_dask=False, use_processes=True)
        hmd.load_nc_files(str(tmp_path))
        values = hmd.ds.psd.values
    assert np.array_equal(values, ds.psd.values[:4000])


def test_all_settings_are_saved(tmp_path):
    path = str(tmp_path / "qc.nc")
    qc = run_qc(add_electronic(make_psd(), 5000, 9000), tidal_min_reach_hz=50,
                run_t3=False)
    qc.to_measurement().to_netcdf(path)
    saved = Measurement()
    saved.from_netcdf(path)
    settings = saved.metadata["measurements_parameters"].iloc[0]
    public = set(inspect.signature(HMDQualityChecker).parameters) - {"hmd"}
    assert public <= set(settings)
    assert settings["tidal_min_reach_hz"] == 50 and not settings["run_t3"]
