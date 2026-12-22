# The image the containerised eval runner uses (forge-evals run --docker).
#
# Why a custom image at all: the eval grades every task with
# `python -m pytest -q`, and the container runs with --network none, so pytest
# must already be inside the image - it cannot be pip-installed at grade time.
# python:3.12-slim does not ship pytest, so we bake it in once.
#
# Build (network needed here, not at run time):
#   docker build -t forge-evals:py312 -f evals/Dockerfile .
FROM python:3.12-slim

# Pinned so a rebuild grades identically. Nothing else is installed: the task
# repos are pure-stdlib Python, and a smaller surface is easier to trust.
RUN pip install --no-cache-dir "pytest==8.3.4" \
    && python -m pytest --version

# The runner mounts each task's fresh workspace here and sets -w to it.
WORKDIR /work
