from typing import Annotated, Literal

import typer
from hip_cargo import Directory, File, StimelaMeta, parse_upath, stimela_cab, stimela_output


@stimela_cab(
    name="mosaic",
    info="Combine the partitions of a datatree into band mean images.",
    policies={"pass_missing_as_none": True},
)
@stimela_output(
    dtype="Directory",
    name="datatree",
    info="Datatree store with the band mean images populated.",
    implicit="{current.store}",
)
def mosaic(
    store: Annotated[
        Directory,
        typer.Option(
            ...,
            parser=parse_upath,
            help="Datatree store written by spimple init",
        ),
    ],
    output_filename: Annotated[
        File | None,
        typer.Option(
            parser=parse_upath,
            help="Basename for the rendered FITS files",
        ),
        StimelaMeta(
            must_exist=False,
            path_policies={
                "write_parent": True,
            },
        ),
    ] = None,
    eta: Annotated[
        float,
        typer.Option(
            help="Tikhonov floor keeping the solve finite where no partition covers",
        ),
    ] = 0.001,
    products: Annotated[
        str,
        typer.Option(
            help="Products to combine. a is apparent. i is intrinsic. k is mixed",
        ),
    ] = "aik",
    fits_outputs: Annotated[
        str,
        typer.Option(
            help="Products to render as FITS. Lowercase is MFS and uppercase is a cube",
        ),
    ] = "I",
    fits_output_folder: Annotated[
        Directory | None,
        typer.Option(
            parser=parse_upath,
            help="Folder the rendered FITS are written to",
        ),
        StimelaMeta(
            must_exist=False,
            mkdir=False,
            path_policies={
                "write_parent": True,
            },
        ),
    ] = None,
    out_dtype: Annotated[
        str,
        typer.Option(
            help="Data type of output. Default is single precision",
        ),
    ] = "f4",
    nthreads: Annotated[
        int | None,
        typer.Option(
            help="Number of threads to use per worker",
        ),
    ] = None,
    nworkers: Annotated[
        int,
        typer.Option(
            help="Number of workers to use for parallel processing",
        ),
    ] = 1,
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
    Combine the partitions of a datatree into band mean images.
    """
    params = dict(
        store=store,
        output_filename=output_filename,
        eta=eta,
        products=products,
        fits_outputs=fits_outputs,
        fits_output_folder=fits_output_folder,
        out_dtype=out_dtype,
        nthreads=nthreads,
        nworkers=nworkers,
    )

    if backend == "native" or backend == "auto":
        # Only a missing install falls back to the container, so only the
        # imports and the pre-flight are guarded; the core call is not.
        try:
            from hip_cargo.utils.runner import preflight  # noqa: E402

            # Check the extras this run needs and remote must_exist URIs before any work.
            preflight(mosaic, params)
            from spimple.core.mosaic import mosaic as mosaic_core  # noqa: E402
        except ImportError as exc:
            # A failed import from this package is a bug, not a missing install.
            if backend == "native" or (exc.name or "").split(".")[0] == "spimple":
                raise
            typer.echo(f"Cannot run natively ({exc!r}); falling back to a container.", err=True)
        else:
            mosaic_core(**params)
            return

    # Resolve container image from installed package metadata
    from hip_cargo.utils.config import get_container_image  # noqa: E402
    from hip_cargo.utils.runner import run_in_container  # noqa: E402

    image = get_container_image("spimple")
    if image is None:
        raise RuntimeError("No Container URL in spimple metadata.")

    run_in_container(
        mosaic,
        params,
        image=image,
        backend=backend,
        always_pull_images=always_pull_images,
    )
