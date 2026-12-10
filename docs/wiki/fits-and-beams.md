---
type: reference
title: FITS and beam conventions
description: The header conventions spimple's I/O assumes, and the beam-model layouts it expects.
tags: [fits, wcs, beams, conventions]
timestamp: 2026-12-10
last_verified_commit: 0342da7
---

# FITS and beam conventions

What `utils/fits.py` and `utils/beam.py` assume about their inputs. Read before touching
either, or before building a test fixture.

## The frequency axis lives on CTYPE3 *or* CTYPE4

Both conventions occur in real WSClean and CASA output, and spimple is **not uniform**
about which it expects:

| Consumer | Convention |
|---|---|
| `imconv`, `binterp`, `load_cube` | Detect it with `freq_axis_of`: `CTYPE4` first, then `CTYPE3`, else raise. Frequencies come from `band_frequencies`, so they are exact for an unevenly spaced cube. |
| `utils/mosaic.mosaic_info` | Hardcodes `data_from_header(hdr, axis=3)` and reads `NAXIS3`/`NAXIS4` directly. **Requires frequency on CTYPE3.** |

`tests/conftest.py` fixtures both — `image_cube` (CTYPE4) and `image_cube_ctype3`. A test
that hands a CTYPE4 cube to `mosaic_info` fails in confusing ways.

### The numpy ↔ FITS axis inversion

astropy maps numpy axes to FITS axes in reverse. A numpy array of shape `(a, b, c, d)`
becomes `NAXIS1=d, NAXIS2=c, NAXIS3=b, NAXIS4=a`. So:

- frequency on **CTYPE4** → frequency is numpy axis **0** → shape `(nchan, 1, ny, nx)`
- frequency on **CTYPE3** → frequency is numpy axis **1** → shape `(1, nchan, ny, nx)`

`load_fits` then applies its own transpose, `(1, 0, 3, 2)`, so what the core code receives
is `(NAXIS3, NAXIS4, NAXIS1, NAXIS2)`. Getting this backwards is the single easiest way to
write a fixture that loads without error and means something different from what you
intended.

## `data_from_header` returns CRVAL, not the band centre

```python
freqs, ref_freq = data_from_header(hdr, axis=4)
```

`freqs` is the full coordinate array; `ref_freq` is **`CRVAL<axis>`** — the value at the
reference pixel. With the usual `CRPIX=1` that is the *first* channel, not the middle one.
Do not assume `ref_freq == freqs[freqs.size // 2]`.

## Per-channel restoring beams

Cubes carry one set of beam keywords per channel, one-indexed:

```
BMAJ1, BMIN1, BPA1
BMAJ2, BMIN2, BPA2
...
```

plus a scalar `BMAJ`/`BMIN`/`BPA` for the MFS beam. `imconv` and `spifit` read the
per-channel set to work out each channel's native resolution before convolving to a common
one. Some headers spell the position angle `PA<n>` instead of `BPA<n>`; the code tries
`BPA<n>` first and falls back.

Units are **degrees** throughout the header. `Gaussian2D` takes its position angle in
radians — see the docstring on `add_beampars`.

### Flux scaling on convolution

The data are **Jy/beam**. Convolving from a native beam to a coarser common beam therefore
*multiplies* the summed pixel values by the ratio of beam areas — it does not conserve the
pixel sum, and the peak generally rises rather than falls.
`tests/test_imconv.py::test_convolution_scales_flux_by_the_beam_area_ratio` pins that
ratio, and is the check that catches a normalisation regression in `convolve2gaussres`.

## Beam models

### FITS real/imaginary pattern

`--beam-model` is a path *prefix*, not a file. The loader globs
`<prefix>*_*.fits` in the prefix's parent directory and matches on the tail of each name:

```
/home/user/beams/meerkat_lband_xx_re.fits
/home/user/beams/meerkat_lband_xx_im.fits
/home/user/beams/meerkat_lband_yy_re.fits
/home/user/beams/meerkat_lband_yy_im.fits
```

so you pass `--beam-model /home/user/beams/meerkat_lband`. Correlation names come from
`corr_type`: `linear` → `XX`/`YY`, `circular` → `LL`/`RR`. Anything else raises `KeyError`.
The power beam is `(|corr1|² + |corr2|²) / 2`.

The beam header must use `CUNIT1`/`CUNIT2` of `deg`, and its `l`/`m` extent must cover the
image's — a beam smaller than the field raises "The supplied beam is not large enough".

**This path is currently broken.** See `design-decisions.md` § "The FITS primary-beam path
is internally inconsistent".

### JimBeam

`imconv` and `spifit` accept the literal string `JimBeam` as `--beam-model`, which pulls an
analytic MeerKAT beam from `katbeam` instead of reading files. The `--band` option selects
the model:

| `--band` | katbeam model |
|---|---|
| `L` | `MKAT-AA-L-JIM-2020` |
| `UHF` | `MKAT-AA-UHF-JIM-2020` |
| `S` | `MKAT-AA-S-JIM-2020` |

`binterp` has **no** JimBeam path and no `--band` option, despite its CLI docs having
historically implied otherwise.

### Measurement sets and parallactic angle

Passing `--ms` makes the beam path compute parallactic angles and unflagged-visibility
counts per time, so the beam is averaged over the observation rather than evaluated at a
single instant. `--sparsify-time` subsamples the time axis to keep that affordable, and
`--field` picks the field whose phase centre is used. Antenna positions are checked for
consistency across multiple measurement sets.


## The DataTree path uses different I/O

Everything above describes the FITS-to-FITS commands (`imconv`, `binterp`). The DataTree
path — `init`, `mosaic`, `spifit` — differs deliberately:

- **Arrays are (Y, X).** `load_fits` keeps its legacy `(1, 0, 3, 2)` transpose into (X, Y)
  for the FITS-to-FITS commands. The tree path instead uses **`load_cube`**, which returns
  `(nband, ncorr, ny, nx)` with the FITS raster untouched, and **`save_fits(yx_order=True)`**
  to write it back.
- **`load_cube` resolves the frequency-axis fork in one place.** It detects `CTYPE3` versus
  `CTYPE4` itself and moves frequency to axis 0. Previously `imconv`, `spifit` and
  `mosaic_info` each re-implemented that detection, and inconsistently — the trap this page
  and `AGENTS.md` both warned about. Pinned by asserting `load_cube` returns identical
  arrays for the `image_cube` and `image_cube_ctype3` fixtures.
- **Beams come from `utils/beamsource.py`,** which supports `JimBeam`, a FITS cube and a
  meerkat-beams `.bds.zarr`, each evaluated on the partition's own grid around its own
  phase centre and then reprojected. The FITS backend goes through `reproject_interp`, so
  the pixel-exact coordinate match `imconv`/`spifit` demand is no longer required — a
  `binterp` output cube is a valid `init --beam-model`.
- **The MS-derived DDE path (`utils/beam.py`) is now reachable only from `binterp`.** It is
  deliberately not an `init` backend, and its documented defects are unchanged.

See [datatree-contract.md](datatree-contract.md) for the store layout itself.

## Header conventions are pfb-imaging's

`utils/fits.py` copies pfb-imaging's header conventions (from `pfb_imaging/utils/fits.py`)
rather than importing them, so spimple does not depend on pfb-imaging:

- **`image_header`** puts the mandatory cards first and sets `BTYPE = 'Intensity'`.
  Callers override `BTYPE` for other quantities in casacore's vocabulary, which maps any
  value it does not know to Intensity: `spifit` writes `Spectral Index` for alpha and its
  error and `Beam` for the power beam.
- **The STOKES axis follows the Stokes labels** (`set_wcs(stokes=...)`, from a tree's
  `corr` coordinate). An evenly spaced selection (`I`, `IV`, `QU`) gets an exact linear
  axis; an uneven one (`IQV`) keeps its planes, falls back to `CDELT4 = 1` and records the
  true labels in a `POLAXIS` card. Correlation labels such as `XX` keep a plain axis.
- **`save_fits(data, name, hdr, ...)`** takes pfb-imaging's argument order and writes
  C-ordered data.
- **`ORIGIN`** is `spimple: v<version>`, and `LONPOLE`, `LATPOLE`, `RADESYS` and `MJDREF`
  are kept as `WCS.to_header` writes them.

## Unevenly spaced bands: a linear axis plus an exact alternate

A band's effective frequency moves with flagging, so a pfb tree's `freq_out` values are
usually unevenly spaced. One linear `FREQ` axis cannot describe them, and a FITS `-TAB`
lookup table as the *primary* axis is worse: casacore (CASA, CARTA) cannot parse it and
falls back to a dummy coordinate system for the whole image, sky axes included;
header-only readers see frequencies of 1, 2, 3 Hz; and `WCS(header)` raises without the
HDU list. So spimple writes both:

- **The primary axis stays linear.** `linear_frequency_axis` puts the reference pixel on
  the middle plane, as pfb-imaging does, with the mean spacing as `CDELT`. The middle plane
  is exact and the axis spans the band's width; the other planes are approximate. On an
  evenly spaced grid the mean spacing equals pfb-imaging's `freqs[1] - freqs[0]`.
- **The exact centres go in alternate WCS `F`** (`EXACT_FREQ_KEY`, `WCSNAMEF =
  'EXACT-FREQ'`): a copy of the primary description whose frequency axis is `FREQ-TAB`,
  indexing one float64 vector per plane in the `WCS-TAB` binary table (FITS WCS Paper
  III). astropy reads it with `WCS(header, hdul, key="F")`.
- **`save_fits(..., freqs=...)` decides.** It adds the alternate only when some plane sits
  more than `EXACT_FREQ_RTOL` (1e-6) of the spacing off the primary axis. The tolerance
  is relative because `WCS.to_header` keeps 14 significant digits: an evenly spaced
  `linspace` grid then rounds by ~5e-5 Hz, which an absolute 1e-5 Hz tolerance mistook
  for uneven spacing. A tabulated primary axis in the header is rewritten as linear.
- **A copied header loses its alternate.** `save_fits` always drops alternate `F` cards
  it did not just write, since the table they point at is not copied with the header.
  `imconv` relies on this.
- **Readers use `band_frequencies`**: the alternate when present, a primary `FREQ-TAB`
  axis from another writer, else the linear axis. `load_cube`, `init`'s
  `frequencies_of`, `imconv` and `binterp` all go through it.

`imconv` and `binterp` pass the exact frequencies on only when the input has frequency on
`CTYPE4`: their legacy transpose writes the bands on FITS axis 4, so a `CTYPE3` input's
copied header does not describe the written axes. That predates this change.

Pinned by `test_uneven_bands_keep_a_linear_axis_and_an_exact_alternate`,
`test_evenly_spaced_bands_stay_linear`, `test_casacore_reads_an_uneven_cube` and
`test_render_records_uneven_band_centres_exactly`.

### Spectral fit error maps

`spifit` writes the square root of the scatter-scaled parameter variance in both error
maps, so `alpha_err` and `I0_err` are standard deviations. `fit_spi_components` scales by
the reduced chi-squared with the degrees of freedom floored at 1, so a two-band fit is
exact and reports zero error. Alpha, its error and the power beam are dimensionless; I0
and its error are Jy/beam. Pinned by `test_error_maps_are_standard_deviations`.
