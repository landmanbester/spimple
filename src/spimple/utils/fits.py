"""FITS I/O and WCS helpers.

The header conventions follow pfb-imaging's ``pfb_imaging/utils/fits.py``: a
Stokes-aware STOKES axis with a POLAXIS card when it cannot be linear, the card
order ``image_header`` sets, C-ordered data and CASA's BEAMS table. They are
copied rather than imported, so spimple does not depend on pfb-imaging.

Unevenly spaced bands are spimple's own addition. The primary frequency axis
always stays linear, because casacore and header-only readers cannot read a
tabulated one. ``save_fits`` adds the exact band frequencies as an alternate WCS
(``EXACT_FREQ_KEY``) whose frequency axis is a FITS ``-TAB`` lookup table, and
``band_frequencies`` reads them back.
"""

import glob
import re
import warnings
from datetime import datetime, timezone

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning

from spimple import __version__

# FITS Stokes parameter indices (FITS standard)
STOKES_FITS_INDEX = {"I": 1, "Q": 2, "U": 3, "V": 4}

# Comment of the POLAXIS card, which names each plane when the STOKES axis cannot
POLAXIS_COMMENT = "Stokes of each plane; the STOKES axis is not linear"

# Alternate WCS carrying the exact band frequencies of an unevenly spaced cube
EXACT_FREQ_KEY = "F"
EXACT_FREQ_NAME = "EXACT-FREQ"
EXACT_FREQ_EXTNAME = "WCS-TAB"
EXACT_FREQ_COLUMN = "FREQUENCY"
# A plane further than this fraction of the channel spacing from the linear axis
# gets the exact alternate. WCS.to_header keeps 14 significant digits, so an
# evenly spaced axis rounds by ~1e-13 of the spacing and stays linear.
EXACT_FREQ_RTOL = 1e-6

# MJD seconds at the unix epoch
_MJD_UNIX_EPOCH_SECONDS = 3506716800.0

# Keywords of a WCS description, suffixed with its key letter in an alternate
_ALT_WCS_KEYWORD = re.compile(
    r"(WCSAXES|WCSNAME|CTYPE\d|CRVAL\d|CRPIX\d|CDELT\d|CUNIT\d|CROTA\d|PC\d_\d|CD\d_\d|PS\d_\d|PV\d_\d"
    r"|LONPOLE|LATPOLE|RADESYS|EQUINOX|SPECSYS|RESTFRQ|MJDREF)"
)


def to4d(data):
    if data.ndim == 4:
        return data
    if data.ndim == 2:
        return data[None, None]
    if data.ndim == 3:
        return data[None]
    if data.ndim == 1:
        return data[None, None, None]
    raise ValueError("Only arrays with ndim <= 4 can be broadcast to 4D.")


def data_from_header(hdr, axis=3):
    npix = hdr["NAXIS" + str(axis)]
    refpix = hdr["CRPIX" + str(axis)]
    delta = hdr["CDELT" + str(axis)]
    ref_val = hdr["CRVAL" + str(axis)]
    return ref_val + np.arange(1 - refpix, 1 + npix - refpix) * delta, ref_val


def freq_axis_of(hdr) -> int:
    """Return the FITS axis number carrying frequency, 3 or 4.

    Args:
        hdr: FITS header.

    Returns:
        3 or 4.

    Raises:
        ValueError: If neither CTYPE3 nor CTYPE4 is a frequency axis.
    """
    for axis in (4, 3):
        ctype = hdr.get(f"CTYPE{axis}", "")
        if str(ctype).lower() in ("freq", "freq-tab", "speclnmf"):
            return axis
    raise ValueError("Freq axis must be 3rd or 4th")


def band_frequencies(name, hdr=None) -> np.ndarray:
    """Return the frequency of every plane of a FITS image, in Hz.

    Reads the exact alternate WCS when ``save_fits`` wrote one, and a primary
    ``FREQ-TAB`` axis from another writer. Otherwise the linear primary axis is
    exact.

    Args:
        name: Path to the FITS file.
        hdr: Its primary header, if already read.

    Returns:
        The (nplane,) frequencies.
    """
    hdr = fits.getheader(name) if hdr is None else hdr
    axis = freq_axis_of(hdr)
    if str(hdr[f"CTYPE{axis}"]).upper() == "FREQ-TAB":
        key = " "
    elif str(hdr.get(f"CTYPE{axis}{EXACT_FREQ_KEY}", "")).upper() == "FREQ-TAB":
        key = EXACT_FREQ_KEY
    else:
        return data_from_header(hdr, axis)[0]
    with fits.open(name) as hdus:
        spectral = _wcs(hdr, hdus, key=key).spectral
        return spectral.pixel_to_world_values(np.arange(hdr[f"NAXIS{axis}"]))


def load_fits(name, dtype=np.float32):
    data = fits.getdata(name)
    data = np.transpose(to4d(data), axes=(1, 0, 3, 2))  # fits and beams table
    return np.require(data, dtype=dtype, requirements="C")


def load_cube(name, dtype=np.float32):
    """Load a FITS cube as (nband, ncorr, ny, nx) with the raster preserved.

    astropy maps numpy axes to FITS axes in reverse, so the data arrives as
    (NAXIS4, NAXIS3, NAXIS2, NAXIS1). This detects which of NAXIS3/NAXIS4 is
    frequency and moves it to axis 0, leaving the (ny, nx) raster alone. Use
    this on the DataTree path; ``load_fits`` keeps its legacy (X, Y) transpose
    for the FITS-to-FITS commands.

    Args:
        name: Path to the FITS file.
        dtype: Output dtype.

    Returns:
        A tuple of the (nband, ncorr, ny, nx) cube and the exact (nband,)
        frequencies (see ``band_frequencies``).
    """
    hdr = fits.getheader(name)
    data = to4d(fits.getdata(name))
    axis = freq_axis_of(hdr)
    # numpy axis 0 is NAXIS4, numpy axis 1 is NAXIS3
    band_axis = 0 if axis == 4 else 1
    corr_axis = 1 - band_axis
    cube = np.transpose(data, axes=(band_axis, corr_axis, 2, 3))
    freqs = band_frequencies(name, hdr)
    return np.require(cube, dtype=dtype, requirements="C"), freqs


def linear_frequency_axis(freqs) -> tuple[int, float, float]:
    """CRPIX, CRVAL and CDELT of the linear frequency axis through ``freqs``.

    As in pfb-imaging, the reference pixel is the middle plane. The increment is
    the mean spacing, which equals pfb-imaging's ``freqs[1] - freqs[0]`` on an
    evenly spaced axis and spans the band on an uneven one.

    Args:
        freqs: (nplane,) frequencies in Hz, nplane >= 1.

    Returns:
        ``(crpix, crval, cdelt)``, with ``crpix`` one-based.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    if freqs.size == 1:
        return 1, float(freqs[0]), 1.0
    crpix = freqs.size // 2 + 1
    return crpix, float(freqs[crpix - 1]), float((freqs[-1] - freqs[0]) / (freqs.size - 1))


def _is_alternate_wcs_card(keyword, key):
    """True if ``keyword`` belongs to the alternate WCS ``key``."""
    return keyword.endswith(key) and _ALT_WCS_KEYWORD.fullmatch(keyword[:-1]) is not None


def _drop_alternate_wcs(hdr, key):
    """Remove every card of the alternate WCS ``key`` from ``hdr`` in place."""
    for card in [k for k in hdr if _is_alternate_wcs_card(k, key)]:
        del hdr[card]


def _wcs(hdr, fobj=None, key=" "):
    """WCS of a header, without astropy's notes on the cards it normalises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(hdr, fobj, key=key)


def exact_frequency_table(hdr, freqs):
    """Describe unevenly spaced planes exactly, in an alternate WCS of ``hdr``.

    Leaves a linear primary frequency axis alone and rewrites a tabulated one as
    linear, so every reader gets a usable axis. When some plane sits more than
    ``EXACT_FREQ_RTOL`` of the spacing off that axis, adds the alternate
    description ``EXACT_FREQ_KEY``, a copy of the primary one whose frequency
    axis indexes a FITS WCS Paper III lookup table (one row, one vector).

    Args:
        hdr: Primary header with its NAXISn set, modified in place.
        freqs: (nplane,) frequency of each plane on the header's frequency axis.

    Returns:
        The lookup table HDU to append, or None when the linear axis is exact.

    Raises:
        ValueError: If the plane count differs from the frequency axis length.
    """
    values = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    axis = freq_axis_of(hdr)
    if values.size != hdr[f"NAXIS{axis}"]:
        raise ValueError(f"{values.size} frequencies for a FITS frequency axis of {hdr[f'NAXIS{axis}']} planes")
    if str(hdr[f"CTYPE{axis}"]).upper() == "FREQ-TAB":
        crpix, crval, cdelt = linear_frequency_axis(values)
        hdr.update({f"CTYPE{axis}": "FREQ", f"CUNIT{axis}": "Hz"})
        hdr.update({f"CRPIX{axis}": crpix, f"CRVAL{axis}": crval, f"CDELT{axis}": cdelt})
        for card in [k for k in hdr if re.fullmatch(rf"P[SV]{axis}_\d+", k)]:
            del hdr[card]
    linear = data_from_header(hdr, axis)[0]
    if values.size == 1 or np.max(np.abs(values - linear)) <= EXACT_FREQ_RTOL * abs(hdr[f"CDELT{axis}"]):
        return None

    key = EXACT_FREQ_KEY
    alternate = _wcs(hdr).to_header(key=key)
    hdr.update({k: alternate[k] for k in alternate if _is_alternate_wcs_card(k, key)})
    hdr[f"WCSNAME{key}"] = EXACT_FREQ_NAME
    hdr[f"CTYPE{axis}{key}"] = "FREQ-TAB"
    hdr[f"CUNIT{axis}{key}"] = "Hz"
    # pixel p indexes the table at p, so CRPIX = CRVAL = CDELT = 1
    hdr.update({f"CRPIX{axis}{key}": 1.0, f"CRVAL{axis}{key}": 1.0, f"CDELT{axis}{key}": 1.0})
    hdr[f"PS{axis}_0{key}"] = EXACT_FREQ_EXTNAME
    hdr[f"PS{axis}_1{key}"] = EXACT_FREQ_COLUMN
    hdr[f"PV{axis}_1{key}"] = 1  # EXTVER of the table
    column = fits.Column(
        name=EXACT_FREQ_COLUMN, format=f"{values.size}D", unit="Hz", dim=f"(1,{values.size})", array=[values]
    )
    table = fits.BinTableHDU.from_columns([column], name=EXACT_FREQ_EXTNAME)
    table.header["EXTVER"] = 1
    return table


def save_fits(data, name, hdr, overwrite=True, dtype=np.float32, beams_hdu=None, yx_order=False, freqs=None):
    """Write an array to FITS.

    The argument order and C-ordered data follow pfb-imaging's ``save_fits``.

    Args:
        data: (nband, ncorr, ny, nx) when yx_order is True, otherwise a legacy
            x-major array that is transposed as it always was.
        name: Output path.
        hdr: FITS header. It is copied, not modified.
        overwrite: Overwrite an existing file.
        dtype: Output dtype.
        beams_hdu: Optional BEAMS BinTableHDU appended as an extension.
        yx_order: True for DataTree-path arrays, which already carry the FITS
            (ny, nx) raster and need only the band and corr axes swapped onto
            the FREQ and STOKES axes.
        freqs: Exact frequency of each plane on the header's frequency axis, in
            Hz. Unevenly spaced planes get the exact alternate WCS
            (``exact_frequency_table``).
    """
    hdu = fits.PrimaryHDU(header=hdr)
    if yx_order:
        # data is already (..., ny, nx), the FITS raster; only move band and
        # corr onto the FITS FREQ and STOKES axis order
        data = np.transpose(to4d(data), axes=(1, 0, 2, 3))
    else:
        # legacy x-major (..., nx, ny) input
        data = np.transpose(to4d(data), axes=(1, 0, 3, 2))
    hdu.data = np.require(data, dtype=dtype, requirements="C")
    hdus = [hdu]
    if beams_hdu is not None:
        hdus.append(beams_hdu)
    # a header copied from another file can carry an exact description whose
    # lookup table is not written here
    _drop_alternate_wcs(hdu.header, EXACT_FREQ_KEY)
    if freqs is not None:
        table = exact_frequency_table(hdu.header, freqs)
        if table is not None:
            hdus.append(table)
    fits.HDUList(hdus).writeto(name, overwrite=overwrite)


def fits_stokes_axis(stokes):
    """CRVAL and CDELT of the FITS STOKES axis for planes stored in IQUV order.

    A FITS STOKES axis is linear, so it labels a selection only when the
    selection's codes are evenly spaced. IV is (CDELT 3). IQV and IUV are not:
    they keep their planes, unpadded, and fall back to CDELT 1 from the first
    plane, which mislabels the later planes. Callers then record the true
    labels in the POLAXIS card.

    Args:
        stokes: Ordered Stokes labels of the image planes, e.g. ``["I", "V"]``.

    Returns:
        ``(crval, cdelt, exact)``; ``exact`` is False when the axis mislabels planes.
    """
    codes = [STOKES_FITS_INDEX[s] for s in stokes]
    step = codes[1] - codes[0] if len(codes) > 1 else 1
    exact = all(code == codes[0] + i * step for i, code in enumerate(codes))
    return codes[0], step if exact else 1, exact


def stokes_labels(corr) -> list[str] | None:
    """Return ``corr`` as Stokes labels for ``set_wcs``, or None if it is not Stokes.

    Args:
        corr: Correlation labels of the image planes.
    """
    labels = [str(c) for c in np.atleast_1d(corr)]
    return labels if all(label in STOKES_FITS_INDEX for label in labels) else None


def image_header(wcs, fits_shape, unit):
    """Build a primary header with the mandatory cards first.

    Args:
        wcs: The image WCS.
        fits_shape: (NAXIS1, NAXIS2, ...) sizes.
        unit: BUNIT value.
    """
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = len(fits_shape)
    for axis, size in enumerate(fits_shape, 1):
        hdr[f"NAXIS{axis}"] = size
    hdr["EXTEND"] = True
    hdr["BSCALE"] = 1.0
    hdr["BZERO"] = 0.0
    hdr["BUNIT"] = unit
    hdr["BTYPE"] = "Intensity"
    hdr.update(wcs.to_header())
    return hdr


def set_wcs(
    cell_x,
    cell_y,
    nx,
    ny,
    radec,
    freq,
    unit="Jy/beam",
    gausspar=None,
    gausspars=None,
    ms_time=None,
    time_is_unix=False,
    header=True,
    casambm=True,
    ncorr=None,
    l0=0.0,
    m0=0.0,
    stokes=None,
):
    """
    cell_x/y - cell sizes in degrees
    nx/y - number of x and y pixels
    radec - right ascention and declination in radians
    freq - frequencies in Hz
    unit - Jy/beam or Jy/pixel
    gausspar - MFS beam parameters, in pixels and radians
    gausspars - per-plane beam parameters of a cube, in pixels and radians
    ms_time - measurement set time
    time_is_unix - if True, ms_time is already in unix seconds (the DataTree
        convention); otherwise it is MSv2 MJD seconds
    header - if True, return a header, otherwise return a WCS object
    casambm - if True, add the CASAMBM keyword to the header
    ncorr - number of image planes when stokes is omitted (default 1); given
        with stokes, it must equal len(stokes)
    l0/m0 - image-centre offset from the tangent point in radians. CRVAL stays
        the tangent point; CRPIX shifts so the centre pixel lands on the target
    stokes - ordered Stokes labels of the image planes; they set the STOKES
        axis and its length

    An unevenly spaced ``freq`` gets the linear axis of ``linear_frequency_axis``.
    Pass the same ``freq`` to ``save_fits`` to record the exact frequencies.
    """

    w = WCS(naxis=4)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN", "FREQ", "STOKES"]
    w.wcs.cdelt[0] = -cell_x
    w.wcs.cdelt[1] = cell_y
    stokes_value, step, exact = 1, 1, True
    if stokes is not None:
        stokes = [str(s) for s in stokes]
        stokes_value, step, exact = fits_stokes_axis(stokes)
        if ncorr is not None and ncorr != len(stokes):
            raise ValueError(f"ncorr={ncorr} disagrees with the {len(stokes)} Stokes labels {','.join(stokes)}")
        ncorr = len(stokes)
    elif ncorr is None:
        ncorr = 1
    w.wcs.cdelt[3] = step
    w.wcs.cunit[0] = "deg"
    w.wcs.cunit[1] = "deg"
    w.wcs.cunit[2] = "Hz"
    w.wcs.cunit[3] = ""
    nchan = np.size(freq)
    crpix3, ref_freq, df = linear_frequency_axis(freq)
    w.wcs.cdelt[2] = df
    w.wcs.crval = [radec[0] * 180.0 / np.pi, radec[1] * 180.0 / np.pi, ref_freq, stokes_value]
    # CRVAL stays the tangent point; an l0/m0 offset shifts CRPIX so the centre
    # pixel lands on the target. The RA axis has cdelt = -cell_x, so its sign is
    # opposite the Dec axis's.
    crpix_x = 1 + nx // 2 + np.rad2deg(l0) / cell_x
    crpix_y = 1 + ny // 2 - np.rad2deg(m0) / cell_y
    w.wcs.crpix = [crpix_x, crpix_y, crpix3, 1]
    w.wcs.equinox = 2000.0

    if not header:
        return w

    header = image_header(w, (nx, ny, nchan, ncorr), unit)
    if not exact:
        header["POLAXIS"] = (",".join(stokes), POLAXIS_COMMENT)
    header["RESTFRQ"] = ref_freq
    header["ORIGIN"] = f"spimple: v{__version__}"
    header["SPECSYS"] = "TOPOCENT"
    if ms_time is not None:
        # MSv2 carries MJD seconds; the DataTree carries unix seconds. Truncate
        # to whole seconds before rendering DATE-OBS so the two header keys agree.
        unix_time = ms_time if time_is_unix else ms_time - _MJD_UNIX_EPOCH_SECONDS
        utc_iso = datetime.fromtimestamp(unix_time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        header["UTC_TIME"] = utc_iso
        t = Time(utc_iso, scale="utc")
        t.format = "fits"
        header["DATE-OBS"] = t.value

    if casambm:
        header["CASAMBM"] = casambm  # we need this to pick up the beams table

    if gausspar is not None or gausspars is not None:
        # gausspar/gausspars arrive in pixels (the PSFPARSF convention) with
        # the angle in radians; unit2deg converts the axes to degrees.
        header = add_beampars(header, gausspar, gausspars=gausspars, unit2deg=cell_x)

    return header


def add_beampars(hdr, gausspar, gausspars=None, unit2deg=1.0):
    """Add beam keywords to a header.

    Args:
        hdr: Header to update in place.
        gausspar: MFS beam (emaj, emin, pa), or a (1, 3) array of it.
        gausspars: (nband, 3) beams of a cube.
        unit2deg: Factor converting emaj and emin to degrees. The position angle
            is in radians, as in ``utils.convolution.Gaussian2D``.

    Returns:
        The header.

    Raises:
        ValueError: If gausspar is not 3 values or gausspars is not (nband, 3).
    """
    if gausspar is not None:
        gausspar = np.asarray(gausspar)
        if gausspar.ndim == 2:
            gausspar = gausspar[0]
        if gausspar.shape != (3,):
            raise ValueError("Invalid value for gausspar")
        if not np.isnan(gausspar).any():
            hdr["BMAJ"] = gausspar[0] * unit2deg
            hdr["BMIN"] = gausspar[1] * unit2deg
            hdr["BPA"] = gausspar[2] * 180 / np.pi

    if gausspars is not None:
        gausspars = np.asarray(gausspars)
        if gausspars.ndim != 2:
            raise ValueError("gausspars should have shape (nband, 3)")
        for i in range(gausspars.shape[0]):
            if not np.isnan(gausspars[i]).any():
                hdr["BMAJ" + str(i + 1)] = gausspars[i, 0] * unit2deg
                hdr["BMIN" + str(i + 1)] = gausspars[i, 1] * unit2deg
                hdr["BPA" + str(i + 1)] = gausspars[i, 2] * 180 / np.pi

    return hdr


def create_beams_table(beams_data, cell2deg):
    """Build a CASA-style BEAMS BinTableHDU from per-band, per-corr resolutions.

    Args:
        beams_data: DataArray with dims (band, corr, bpar) and the bpar
            coordinate ["BMAJ", "BMIN", "BPA"], in pixels, pixels and radians.
        cell2deg: Cell size in degrees, converting the axes to degrees.

    Returns:
        An astropy BinTableHDU named BEAMS.
    """
    nband = beams_data.band.size
    npol = beams_data.corr.size
    band_id = []
    pol_id = []
    for b in range(nband):
        for p in range(npol):
            band_id.append(b)
            pol_id.append(p)

    bmaj = beams_data.sel({"bpar": "BMAJ"}).values.ravel() * cell2deg
    bmin = beams_data.sel({"bpar": "BMIN"}).values.ravel() * cell2deg
    bpa = beams_data.sel({"bpar": "BPA"}).values.ravel() * 180 / np.pi
    cols = fits.ColDefs(
        [
            fits.Column(name="BMAJ", format="1E", array=bmaj, unit="deg"),
            fits.Column(name="BMIN", format="1E", array=bmin, unit="deg"),
            fits.Column(name="BPA", format="1E", array=bpa, unit="deg"),
            fits.Column(name="CHAN", format="1J", array=np.array(band_id)),
            fits.Column(name="POL", format="1J", array=np.array(pol_id)),
        ]
    )
    beams_hdu = fits.BinTableHDU.from_columns(cols)
    beams_hdu.name = "BEAMS"
    beams_hdu.header["EXTNAME"] = "BEAMS"
    beams_hdu.header["EXTVER"] = 1
    beams_hdu.header["XTENSION"] = "BINTABLE"
    beams_hdu.header.comments["XTENSION"] = "Binary extension"
    beams_hdu.header["NCHAN"] = nband
    beams_hdu.header["NPOL"] = npol
    return beams_hdu


def beams_table(gausspars, corr, cell_deg):
    """Build a BEAMS BinTableHDU from resolutions in pixel units.

    Args:
        gausspars: ``(nband, ncorr, 3)`` in pixels, pixels, radians.
        corr: correlation labels, length ``ncorr``.
        cell_deg: cell size in degrees, converting the axes to degrees.

    Returns:
        An astropy ``BinTableHDU`` named BEAMS.
    """
    import xarray as xr

    gausspars = np.asarray(gausspars, dtype=float)
    da = xr.DataArray(
        gausspars,
        dims=("band", "corr", "bpar"),
        coords={"band": np.arange(gausspars.shape[0]), "corr": list(corr), "bpar": ["BMAJ", "BMIN", "BPA"]},
    )
    return create_beams_table(da, cell2deg=cell_deg)


def set_header_info(mhdr, ref_freq, freq_axis, beampars=None):
    """
    Creates a new FITS header with updated frequency axis and
    optional beam parameters.

    Copies selected header keys from the input header, sets the
    specified frequency axis to length 1 with the given reference
    frequency, and optionally adds beam parameters (`BMAJ`, `BMIN`, `BPA`)
    if provided.

    Args:
        mhdr: Input FITS header to copy keys from.
        ref_freq: Reference frequency value to set on the specified axis.
        freq_axis: Axis index (3 or 4) to update with the reference frequency.
        beampars: Optional tuple of (major axis, minor axis, position angle)
                  for beam parameters.

    Returns:
        A new astropy.io.fits.Header object with updated frequency and
        optional beam information.
    """
    hdr_keys = [
        "SIMPLE",
        "BITPIX",
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "NAXIS3",
        "NAXIS4",
        "CTYPE1",
        "CTYPE2",
        "CTYPE3",
        "CTYPE4",
        "CRPIX1",
        "CRPIX2",
        "CRPIX3",
        "CRPIX4",
        "CRVAL1",
        "CRVAL2",
        "CRVAL3",
        "CRVAL4",
        "CDELT1",
        "CDELT2",
        "CDELT3",
        "CDELT4",
    ]

    new_hdr = {}
    for key in hdr_keys:
        new_hdr[key] = mhdr[key]

    if freq_axis == 3:
        new_hdr["NAXIS3"] = 1
        new_hdr["CRVAL3"] = ref_freq
    elif freq_axis == 4:
        new_hdr["NAXIS4"] = 1
        new_hdr["CRVAL4"] = ref_freq

    if beampars is not None:
        new_hdr["BMAJ"] = beampars[0]
        new_hdr["BMIN"] = beampars[1]
        new_hdr["BPA"] = beampars[2]

    return fits.Header(new_hdr)


def expand_image_patterns(patterns: list[str]) -> list[str]:
    """Expand glob patterns into a sorted list of existing file paths.

    Replaces the hip-cargo ``expand_patterns`` Typer callback, which was removed
    upstream. This lives in the implementation layer rather than the CLI wrapper
    because the generated cab's ``command:`` targets ``spimple.core.*``, so Stimela
    never executes the wrapper.

    Args:
        patterns: Glob patterns and/or literal paths.

    Returns:
        Sorted, de-duplicated list of matching paths as strings.

    Raises:
        FileNotFoundError: If any pattern matches no existing file.
    """
    expanded: list[str] = []
    for pattern in patterns:
        # Only treat entries containing glob metacharacters as patterns; a literal
        # path is passed straight through so a missing file fails later, where the
        # error message can say what was being read.
        is_glob = any(char in pattern for char in "*?[")
        # Path.glob() raises NotImplementedError for absolute patterns (e.g. the
        # Stimela cab's usual "/data/images/*-image.fits"), so the stdlib glob
        # module is used deliberately here instead of ruff's suggested Path.glob.
        matches = sorted(glob.glob(pattern)) if is_glob else [pattern]
        if not matches:
            msg = f"No files match pattern: {pattern}"
            raise FileNotFoundError(msg)
        expanded.extend(matches)
    return sorted(dict.fromkeys(expanded))
