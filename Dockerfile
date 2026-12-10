# uv is a named stage, not `COPY --from=<image>`, so its version sits on one FROM
# line, where Dependabot's docker entry bumps it. Keep it no older than the uv
# that writes uv.lock, since `uv export --locked` below re-checks the lock with it.
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM python:3.11-slim

# Stream logs as they are written, so stimela and the container fallback show
# progress live.
ENV PYTHONUNBUFFERED=1
# Precompile bytecode at install time: hip-cargo runs docker and podman as the
# calling user, who cannot write __pycache__, so every run would recompile.
ENV UV_COMPILE_BYTECODE=1

WORKDIR /app

COPY --from=uv /uv /uvx /usr/local/bin/

# Install the locked dependencies first, so every architecture gets the versions
# CI tested (and this layer is cached until uv.lock changes), then the package
# itself without re-resolving. --locked fails the build if uv.lock is stale.
# Any `git+` line in `uv export --no-dev --extra full` needs git in the image
# (apt-get install git), and that includes a git pin in a dev or test group for a
# package the extra also lists: uv keeps one source per package. A GitHub archive
# URL (https://github.com/<owner>/<repo>/archive/<sha>.tar.gz) needs no git.
COPY pyproject.toml uv.lock ./
RUN uv export --locked --no-dev --extra full --no-emit-project --no-header -o /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# LICENSE is required by pyproject's license-files glob.
COPY README.md LICENSE ./
COPY src/ src/
RUN uv pip install --system --no-cache --no-deps .

# hip-cargo runs docker and podman as the calling user (--user uid:gid), so HOME
# is / and site-packages is read-only. numba's cache=True (codex-africanus) then
# has nowhere to write and `import spimple.core.binterp` fails. /tmp is
# world-writable. Apptainer binds the host HOME and is unaffected.
ENV NUMBA_CACHE_DIR=/tmp/numba-cache

# Make CLI available
CMD ["spimple", "--help"]
