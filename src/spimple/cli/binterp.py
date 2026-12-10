from typing import Annotated, Literal

import typer
from hip_cargo import (
    File,
    ListStr,
    StimelaMeta,
    parse_list_str,
    parse_upath,
    stimela_cab,
    stimela_output,
)


@stimela_cab(
    name="binterp",
    info="Interpolate and create power beam.",
    policies={"pass_missing_as_none": True},
)
@stimela_output(
    dtype="File",
    name="power-beam",
    info="Interpolated power beam cube on the image coordinate grid.",
    implicit="{current.output-filename}",
)
def binterp(
    images: Annotated[
        ListStr,
        typer.Option(
            ...,
            parser=parse_list_str,
            help="Fits images providing the coordinates to interpolate to",
        ),
    ],
    output_filename: Annotated[
        File,
        typer.Option(
            ...,
            parser=parse_upath,
            help="Path of the output beam cube",
        ),
        StimelaMeta(
            must_exist=False,
            path_policies={
                "write_parent": True,
            },
        ),
    ],
    ms: Annotated[
        ListStr | None,
        typer.Option(
            parser=parse_list_str,
            help="Measurement sets used to make the image. "
            "Used to get parallactic angles when doing primary beam correction.",
        ),
    ] = None,
    field: Annotated[
        int,
        typer.Option(
            help="Field ID",
        ),
    ] = 0,
    beam_model: Annotated[
        File | None,
        typer.Option(
            parser=parse_upath,
            help="Fits beam model to use. "
            "The expected on-disk pattern is path_to_beam/name_corr_re.fits and the matching _im.fits. "
            "Provide only the path up to name, for example /home/user/beams/meerkat_lband. "
            "Patterns matching corr are determined automatically. "
            "Only real and imaginary beam models are currently supported.",
        ),
    ] = None,
    sparsify_time: Annotated[
        int,
        typer.Option(
            help="Used to select a subset of time",
        ),
    ] = 10,
    nthreads: Annotated[
        int | None,
        typer.Option(
            help="Number of threads to use. Defaults to all available",
        ),
    ] = None,
    corr_type: Annotated[
        Literal["linear", "circular"],
        typer.Option(
            help="Correlation type i.e. linear or circular",
        ),
    ] = "linear",
    backend: Annotated[
        Literal["auto", "native", "apptainer", "singularity", "docker", "podman"],
        typer.Option(
            help="Execution backend.",
        ),
        StimelaMeta(
            skip=True,
        ),
    ] = "auto",
    always_pull_images: Annotated[
        bool,
        typer.Option(
            help="Always pull container images, even if cached locally.",
        ),
        StimelaMeta(
            skip=True,
        ),
    ] = False,
):
    """
    Interpolate and create power beam.
    """
    params = dict(
        images=images,
        output_filename=output_filename,
        ms=ms,
        field=field,
        beam_model=beam_model,
        sparsify_time=sparsify_time,
        nthreads=nthreads,
        corr_type=corr_type,
    )

    if backend == "native" or backend == "auto":
        # Only a missing install falls back to the container, so only the
        # imports and the pre-flight are guarded; the core call is not.
        try:
            from hip_cargo.utils.runner import preflight  # noqa: E402

            # Check the extras this run needs and remote must_exist URIs before any work.
            preflight(binterp, params)
            from spimple.core.binterp import binterp as binterp_core  # noqa: E402
        except ImportError as exc:
            # A failed import from this package is a bug, not a missing install.
            if backend == "native" or (exc.name or "").split(".")[0] == "spimple":
                raise
            typer.echo(f"Cannot run natively ({exc!r}); falling back to a container.", err=True)
        else:
            binterp_core(**params)
            return

    # Resolve container image from installed package metadata
    from hip_cargo.utils.config import get_container_image  # noqa: E402
    from hip_cargo.utils.runner import run_in_container  # noqa: E402

    image = get_container_image("spimple")
    if image is None:
        raise RuntimeError("No Container URL in spimple metadata.")

    run_in_container(
        binterp,
        params,
        image=image,
        backend=backend,
        always_pull_images=always_pull_images,
    )
