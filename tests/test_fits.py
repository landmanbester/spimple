"""Unit tests for the shared FITS helpers."""

import numpy as np
import pytest
from astropy.io import fits as afits

from spimple.utils.fits import (
    EXACT_FREQ_EXTNAME,
    EXACT_FREQ_KEY,
    add_beampars,
    band_frequencies,
    create_beams_table,
    data_from_header,
    expand_image_patterns,
    fits_stokes_axis,
    freq_axis_of,
    linear_frequency_axis,
    load_cube,
    load_fits,
    save_fits,
    set_wcs,
    stokes_labels,
    to4d,
)


def test_expand_passes_through_literal_paths():
    assert expand_image_patterns(["a.fits", "b.fits"]) == ["a.fits", "b.fits"]


def test_expand_resolves_globs(tmp_path, monkeypatch):
    for name in ("img_02.fits", "img_01.fits"):
        (tmp_path / name).touch()
    monkeypatch.chdir(tmp_path)

    assert expand_image_patterns(["img_*.fits"]) == ["img_01.fits", "img_02.fits"]


def test_expand_deduplicates(tmp_path, monkeypatch):
    (tmp_path / "img_01.fits").touch()
    monkeypatch.chdir(tmp_path)

    assert expand_image_patterns(["img_*.fits", "img_01.fits"]) == ["img_01.fits"]


def test_expand_raises_on_no_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="No files match pattern"):
        expand_image_patterns(["nothing_*.fits"])


def test_expand_resolves_absolute_globs(tmp_path):
    for name in ("img_02.fits", "img_01.fits"):
        (tmp_path / name).touch()

    pattern = str(tmp_path / "img_*.fits")

    assert expand_image_patterns([pattern]) == [
        str(tmp_path / "img_01.fits"),
        str(tmp_path / "img_02.fits"),
    ]


def test_expand_raises_on_no_match_absolute(tmp_path):
    pattern = str(tmp_path / "nothing_*.fits")

    with pytest.raises(FileNotFoundError, match="No files match pattern"):
        expand_image_patterns([pattern])


EPOCH_VECTORS = [
    (4453401600.0, "2000-01-01 00:00:00", "2000-01-01T00:00:00.000"),
    (5049129600.0, "2018-11-17 00:00:00", "2018-11-17T00:00:00.000"),
    (5.0e9, "2017-04-27 08:53:20", "2017-04-27T08:53:20.000"),
    (4886784123.0, "2013-09-25 00:02:03", "2013-09-25T00:02:03.000"),
]


@pytest.mark.parametrize(("ms_time", "expected_utc", "expected_dateobs"), EPOCH_VECTORS)
def test_epoch_conversion_matches_known_vectors(ms_time, expected_utc, expected_dateobs):
    """MJD seconds -> UTC_TIME / DATE-OBS, pinned against the casacore implementation.

    Vectors were captured from the pre-swap code. astropy agreed on all four to
    better than 2.4e-7 s, far below the whole-second truncation applied here.
    """
    header = set_wcs(
        1 / 3600,
        1 / 3600,
        64,
        64,
        [np.deg2rad(30.0), np.deg2rad(-30.0)],
        np.array([1.0e9]),
        ms_time=ms_time,
    )

    assert header["UTC_TIME"] == expected_utc
    assert header["DATE-OBS"] == expected_dateobs


def test_origin_names_this_package():
    """set_wcs stamped ORIGIN = "pfb-imaging" -- a copy-paste leftover."""
    from spimple import __version__

    header = set_wcs(1 / 3600, 1 / 3600, 64, 64, [0.0, 0.0], np.array([1.0e9]))

    assert header["ORIGIN"] == f"spimple: v{__version__}"


def test_data_from_header_reads_ctype4_frequency(image_cube):
    hdr = afits.getheader(image_cube)

    freqs, ref_freq = data_from_header(hdr, axis=4)

    assert freqs.size == 4
    # ref_freq is CRVAL, i.e. the reference pixel's value, not the band centre.
    assert ref_freq == pytest.approx(hdr["CRVAL4"])


def test_data_from_header_reads_ctype3_frequency(image_cube_ctype3):
    hdr = afits.getheader(image_cube_ctype3)

    freqs, ref_freq = data_from_header(hdr, axis=3)

    assert freqs.size == 4
    assert ref_freq == pytest.approx(hdr["CRVAL3"])


def test_data_from_header_agrees_across_conventions(image_cube, image_cube_ctype3):
    """The same frequencies, whichever FITS axis carries them."""
    freqs4, _ = data_from_header(afits.getheader(image_cube), axis=4)
    freqs3, _ = data_from_header(afits.getheader(image_cube_ctype3), axis=3)

    np.testing.assert_allclose(freqs4, freqs3)


def test_load_save_roundtrip(image_cube, tmp_path):
    hdr = afits.getheader(image_cube)
    data = load_fits(image_cube)
    out = tmp_path / "roundtrip.fits"

    save_fits(data, str(out), hdr)

    np.testing.assert_allclose(load_fits(str(out)), data)


def test_to4d_promotes_lower_rank():
    assert to4d(np.zeros((8, 8))).ndim == 4
    assert to4d(np.zeros((2, 8, 8))).ndim == 4
    assert to4d(np.zeros((1, 2, 8, 8))).shape == (1, 2, 8, 8)


def test_to4d_rejects_5d():
    with pytest.raises(ValueError, match="ndim <= 4"):
        to4d(np.zeros((1, 1, 1, 8, 8)))


def test_add_beampars_writes_keywords(image_cube, beam_params):
    hdr = add_beampars(afits.getheader(image_cube), beam_params)

    assert hdr["BMAJ"] == pytest.approx(beam_params[0])
    assert hdr["BMIN"] == pytest.approx(beam_params[1])


def test_load_cube_is_identical_across_frequency_axis_conventions(image_cube, image_cube_ctype3):
    """The two fixtures hold the same data under CTYPE4 and CTYPE3; load_cube must agree."""
    cube4, freq4 = load_cube(image_cube)
    cube3, freq3 = load_cube(image_cube_ctype3)

    assert cube4.shape == cube3.shape
    np.testing.assert_array_equal(cube4, cube3)
    np.testing.assert_allclose(freq4, freq3)


def test_load_cube_puts_band_first_and_keeps_the_raster(image_cube):
    """Shape is (nband, ncorr, ny, nx) with the FITS rows and columns untouched."""
    cube, freqs = load_cube(image_cube)
    hdr = afits.getheader(image_cube)

    assert cube.ndim == 4
    assert cube.shape[0] == freqs.size
    assert cube.shape[2] == hdr["NAXIS2"]
    assert cube.shape[3] == hdr["NAXIS1"]

    raw = afits.getdata(image_cube)
    np.testing.assert_array_equal(cube[0, 0], raw[0, 0])


def test_save_fits_yx_order_round_trips_through_load_cube(tmp_path):
    """save_fits(yx_order=True) then load_cube is the identity on (nband, ncorr, ny, nx)."""
    nband, ncorr, ny, nx = 3, 1, 5, 7
    rng = np.random.default_rng(0)
    data = rng.normal(size=(nband, ncorr, ny, nx)).astype(np.float32)
    freqs = np.array([1.0e9, 1.1e9, 1.2e9])

    hdr = set_wcs(1 / 3600, 1 / 3600, nx, ny, (0.5, -0.5), freqs)
    name = str(tmp_path / "cube.fits")
    save_fits(data, name, hdr, yx_order=True)

    out, out_freqs = load_cube(name)
    np.testing.assert_allclose(out, data, rtol=1e-6)
    np.testing.assert_allclose(out_freqs, freqs, rtol=1e-9)


def test_freq_axis_of_detects_both_conventions(image_cube, image_cube_ctype3):
    assert freq_axis_of(afits.getheader(image_cube)) == 4
    assert freq_axis_of(afits.getheader(image_cube_ctype3)) == 3


def test_set_wcs_reference_frequency_matches_crpix3():
    """CRVAL3 must be the frequency of the channel CRPIX3 names, one-based."""
    freqs = np.array([1.0e9, 1.1e9, 1.2e9, 1.3e9])
    hdr = set_wcs(1 / 3600, 1 / 3600, 64, 64, (0.5, -0.5), freqs)

    crpix3 = int(hdr["CRPIX3"])
    assert hdr["CRVAL3"] == pytest.approx(freqs[crpix3 - 1])


def test_set_wcs_handles_a_two_channel_cube():
    """Two bands is spifit's minimum; it must not read out of bounds."""
    freqs = np.array([1.0e9, 1.1e9])
    hdr = set_wcs(1 / 3600, 1 / 3600, 64, 64, (0.5, -0.5), freqs)

    assert hdr["CRVAL3"] == pytest.approx(freqs[int(hdr["CRPIX3"]) - 1])


def test_set_wcs_unix_time_agrees_with_mjd_time():
    """time_is_unix shifts the epoch; the same instant must render identically."""
    mjd_seconds = 5.0e9
    unix_seconds = mjd_seconds - 3506716800.0

    from_mjd = set_wcs(1 / 3600, 1 / 3600, 8, 8, (0.5, -0.5), 1.0e9, ms_time=mjd_seconds)
    from_unix = set_wcs(1 / 3600, 1 / 3600, 8, 8, (0.5, -0.5), 1.0e9, ms_time=unix_seconds, time_is_unix=True)

    assert from_mjd["DATE-OBS"] == from_unix["DATE-OBS"]
    assert from_mjd["UTC_TIME"] == from_unix["UTC_TIME"]


def test_set_wcs_target_offset_shifts_crpix_not_crval():
    """l0/m0 move the centre pixel; the tangent point stays put."""
    cell = 1 / 3600
    base = set_wcs(cell, cell, 64, 64, (0.5, -0.5), 1.0e9)
    offset = set_wcs(cell, cell, 64, 64, (0.5, -0.5), 1.0e9, l0=np.deg2rad(cell), m0=0.0)

    assert offset["CRVAL1"] == pytest.approx(base["CRVAL1"])
    assert offset["CRPIX1"] == pytest.approx(base["CRPIX1"] + 1.0)
    assert offset["CRPIX2"] == pytest.approx(base["CRPIX2"])


def test_create_beams_table_converts_pixels_to_degrees():
    import xarray as xr

    cell_deg = 1 / 3600
    pars = np.array([[[8.0, 6.0, 0.5]], [[4.0, 3.0, 0.5]]])  # (nband, ncorr, 3), pixels/radians
    da = xr.DataArray(
        pars,
        dims=("band", "corr", "bpar"),
        coords={"band": [0, 1], "corr": ["I"], "bpar": ["BMAJ", "BMIN", "BPA"]},
    )

    hdu = create_beams_table(da, cell2deg=cell_deg)

    assert hdu.name == "BEAMS"
    np.testing.assert_allclose(hdu.data["BMAJ"], [8.0 * cell_deg, 4.0 * cell_deg], rtol=1e-6)
    np.testing.assert_allclose(hdu.data["BPA"], [np.rad2deg(0.5)] * 2, rtol=1e-6)
    np.testing.assert_array_equal(hdu.data["CHAN"], [0, 1])


# Unevenly spaced band centres, as flagging leaves them: the linear axis through
# the middle plane with the mean spacing misses the others by up to ~16 MHz.
UNEVEN = np.array([906e6, 928e6, 990e6, 1043e6])


def _write_cube(path, freqs, **kwargs):
    cube = np.arange(freqs.size * 6, dtype=np.float32).reshape(freqs.size, 1, 3, 2)
    hdr = set_wcs(0.001, 0.001, 2, 3, (0.5, -1.0), freqs, **kwargs)
    save_fits(cube, str(path), hdr, yx_order=True, freqs=freqs)
    return cube


def test_uneven_bands_keep_a_linear_axis_and_an_exact_alternate(tmp_path):
    """Every reader gets a linear FREQ axis; the exact centres sit in alternate WCS F."""
    from astropy.wcs import WCS

    from spimple.core.init import frequencies_of

    path = tmp_path / "uneven.fits"
    cube = _write_cube(path, UNEVEN)

    with afits.open(path) as hdus:
        hdr = hdus[0].header
        assert hdr["CTYPE3"] == "FREQ"
        assert hdr[f"CTYPE3{EXACT_FREQ_KEY}"] == "FREQ-TAB"
        assert EXACT_FREQ_EXTNAME in hdus
        # the primary axis is centred on the middle plane with the mean spacing
        linear = WCS(hdr).spectral.pixel_to_world_values(np.arange(UNEVEN.size))
        assert linear[2] == pytest.approx(UNEVEN[2])
        assert linear[-1] - linear[0] == pytest.approx(UNEVEN[-1] - UNEVEN[0])
        exact = WCS(hdr, hdus, key=EXACT_FREQ_KEY)
        np.testing.assert_array_equal(exact.spectral.pixel_to_world_values(np.arange(UNEVEN.size)), UNEVEN)
        # the alternate repeats the sky coordinates
        np.testing.assert_allclose(exact.celestial.wcs.crval, WCS(hdr).celestial.wcs.crval)

    data, freqs = load_cube(str(path))
    np.testing.assert_array_equal(data, cube)
    np.testing.assert_array_equal(freqs, UNEVEN)
    np.testing.assert_array_equal(band_frequencies(str(path)), UNEVEN)
    np.testing.assert_array_equal(frequencies_of([str(path)]), UNEVEN)


@pytest.mark.parametrize(
    "freqs",
    [
        pytest.param(np.linspace(856e6, 1712e6, 8), id="8-linspace"),
        pytest.param(np.linspace(856e6, 1712e6, 128), id="128-linspace"),
        pytest.param(856e6 + 208984.375 * (np.arange(8) * 512 + 255.5), id="meerkat-channel-means"),
    ],
)
def test_evenly_spaced_bands_stay_linear(tmp_path, freqs):
    """Header rounding (WCS.to_header keeps 14 digits) must not trigger the table.

    With an absolute 1e-5 Hz tolerance both linspace grids got one.
    """
    path = tmp_path / "even.fits"
    _write_cube(path, freqs)

    with afits.open(path) as hdus:
        assert f"CTYPE3{EXACT_FREQ_KEY}" not in hdus[0].header
        assert EXACT_FREQ_EXTNAME not in hdus
    np.testing.assert_allclose(band_frequencies(str(path)), freqs, rtol=1e-12)


def test_casacore_reads_an_uneven_cube(tmp_path):
    """casacore (CASA, CARTA) has no -TAB support; a tabulated primary axis cost it every coordinate."""
    images = pytest.importorskip("casacore.images")

    path = tmp_path / "uneven.fits"
    _write_cube(path, UNEVEN)
    coords = images.image(str(path)).coordinates()

    assert "spectral" in coords.get_names()
    assert "direction" in coords.get_names()
    assert coords["spectral"].get_referencevalue() == pytest.approx(UNEVEN[UNEVEN.size // 2])


def test_a_tabulated_primary_axis_is_still_read(tmp_path):
    """Files written with FREQ-TAB as the primary axis (by other tools) load exactly."""
    path = tmp_path / "primary_tab.fits"
    _write_cube(path, UNEVEN)
    with afits.open(path) as hdus:
        hdr = hdus[0].header
        hdr.update({"CTYPE3": "FREQ-TAB", "CRVAL3": 1.0, "CDELT3": 1.0, "CRPIX3": 1.0})
        hdr.update({"PS3_0": EXACT_FREQ_EXTNAME, "PS3_1": "FREQUENCY", "PV3_1": 1})
        hdus.writeto(tmp_path / "rewritten.fits")

    np.testing.assert_array_equal(band_frequencies(str(tmp_path / "rewritten.fits")), UNEVEN)


def test_save_fits_rewrites_a_tabulated_primary_axis_as_linear(tmp_path):
    hdr = set_wcs(0.001, 0.001, 2, 3, (0.5, -1.0), UNEVEN)
    hdr.update({"CTYPE3": "FREQ-TAB", "CRVAL3": 1.0, "CDELT3": 1.0, "CRPIX3": 1.0, "PS3_0": "X", "PV3_1": 1})
    save_fits(np.zeros((4, 1, 3, 2)), str(tmp_path / "out.fits"), hdr, yx_order=True, freqs=UNEVEN)

    out = afits.getheader(tmp_path / "out.fits")
    assert out["CTYPE3"] == "FREQ" and "PS3_0" not in out and "PV3_1" not in out
    np.testing.assert_array_equal(band_frequencies(str(tmp_path / "out.fits")), UNEVEN)


def test_save_fits_drops_a_copied_exact_description(tmp_path):
    """A header copied from an uneven cube must not point at a table that is not written."""
    from astropy.wcs import WCS

    src = tmp_path / "uneven.fits"
    cube = _write_cube(src, UNEVEN)
    save_fits(cube, str(tmp_path / "copy.fits"), afits.getheader(src), yx_order=True)

    with afits.open(tmp_path / "copy.fits") as hdus:
        assert not any(key.endswith(EXACT_FREQ_KEY) and key.startswith(("CTYPE", "PS", "PV")) for key in hdus[0].header)
        assert EXACT_FREQ_EXTNAME not in hdus
        WCS(hdus[0].header)  # parses without the table


def test_save_fits_rejects_a_frequency_count_mismatch(tmp_path):
    hdr = set_wcs(0.001, 0.001, 2, 3, (0.5, -1.0), UNEVEN)
    with pytest.raises(ValueError, match="3 frequencies for a FITS frequency axis of 4 planes"):
        save_fits(np.zeros((4, 1, 3, 2)), str(tmp_path / "bad.fits"), hdr, yx_order=True, freqs=UNEVEN[:3])


def test_linear_frequency_axis_matches_pfb_on_an_even_grid():
    """Mean spacing equals pfb-imaging's freqs[1] - freqs[0] when the grid is even."""
    freqs = np.linspace(856e6, 1712e6, 8)
    crpix, crval, cdelt = linear_frequency_axis(freqs)

    assert (crpix, crval) == (5, freqs[4])
    assert cdelt == pytest.approx(freqs[1] - freqs[0], rel=1e-12)
    assert linear_frequency_axis(np.array([1.4e9])) == (1, 1.4e9, 1.0)


@pytest.mark.parametrize(
    ("labels", "expected"),
    [("I", (1, 1, True)), ("V", (4, 1, True)), ("IV", (1, 3, True)), ("QU", (2, 1, True)), ("IQV", (1, 1, False))],
)
def test_fits_stokes_axis(labels, expected):
    assert fits_stokes_axis(list(labels)) == expected


def test_set_wcs_takes_the_plane_count_from_the_stokes_labels():
    hdr = set_wcs(1e-3, 1e-3, 8, 8, (0.0, 0.0), np.array([1e9]), stokes=["Q", "U"])
    assert (hdr["NAXIS4"], hdr["CRVAL4"], hdr["CDELT4"]) == (2, 2, 1)
    with pytest.raises(ValueError, match="ncorr=1 disagrees"):
        set_wcs(1e-3, 1e-3, 8, 8, (0.0, 0.0), np.array([1e9]), ncorr=1, stokes=["Q", "U"])


def test_set_wcs_names_unevenly_spaced_stokes_planes():
    hdr = set_wcs(1e-3, 1e-3, 8, 8, (0.0, 0.0), np.array([1e9]), stokes=["I", "Q", "V"])
    assert (hdr["CRVAL4"], hdr["CDELT4"], hdr["POLAXIS"]) == (1, 1, "I,Q,V")


def test_stokes_labels_rejects_correlations():
    assert stokes_labels(np.array(["I", "V"])) == ["I", "V"]
    assert stokes_labels(["XX", "YY"]) is None
