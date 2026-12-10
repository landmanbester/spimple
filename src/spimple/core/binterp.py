#!/usr/bin/env python

import multiprocessing

import numpy as np
from astropy.io import fits

from spimple.utils.beam import interpolate_beam
from spimple.utils.fits import (
    band_frequencies,
    data_from_header,
    expand_image_patterns,
    freq_axis_of,
    save_fits,
    set_header_info,
)
from spimple.utils.logging import get_logger, log_options

log = get_logger("BINTERP")


def binterp(
    images: list[str],
    output_filename: str,
    ms: list[str] | None = None,
    field: int = 0,
    beam_model: str | None = None,
    sparsify_time: int = 10,
    nthreads: int | None = None,
    corr_type: str = "linear",
):
    """
    Interpolates a primary beam model onto the coordinate grid of a
    specified FITS image and saves the result as a new FITS file.

    This function extracts spatial and frequency coordinates from an input
    FITS image, interpolates the primary beam pattern using optional
    measurement set and beam model information, updates the FITS header
    with relevant frequency metadata, and writes the resulting beam cube
    to the specified output file.
    """
    log_options(log, **locals())

    images = expand_image_patterns(images)

    if not nthreads:
        nthreads = multiprocessing.cpu_count()

    # get coord info
    hdr = fits.getheader(images[0])
    l_coord, ref_l = data_from_header(hdr, axis=1)
    l_coord -= ref_l
    m_coord, ref_m = data_from_header(hdr, axis=2)
    m_coord -= ref_m
    freq_axis = freq_axis_of(hdr)
    # exact, so an image spimple wrote with uneven bands gets its beam at the
    # true frequencies
    freqs = band_frequencies(images[0], hdr)
    ref_freq = hdr[f"CRVAL{freq_axis}"]

    xx, yy = np.meshgrid(l_coord, m_coord, indexing="ij")

    # interpolate primary beam to fits header and optionally average over time
    beam_image = interpolate_beam(
        xx,
        yy,
        freqs,
        beam_model=beam_model,
        ms=ms,
        field=field,
        sparsify_time=sparsify_time,
        corr_type=corr_type,
        nthreads=nthreads,
    )

    # new header for cubes if ref_freqs or freq_axis differs
    new_hdr = set_header_info(hdr, ref_freq, freq_axis)

    # save power beam. The legacy transpose in save_fits writes the bands on
    # FITS axis 4, so the exact frequencies describe them only from there.
    save_fits(beam_image, output_filename, new_hdr, freqs=freqs if freq_axis == 4 else None)
    log.info("Wrote interpolated beam cube to %s", output_filename)
