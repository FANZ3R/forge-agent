"""The containerised eval runner: --docker.

This proves the whole task - the agent's commands AND the grading - runs in a
fresh, network-less container, not on the host. It uses the oracle solver so
it is deterministic and needs no model: the oracle writes the known-good patch
on the host-mounted workspace, then pytest runs inside the container to grade.

Skipped unless docker can actually run the eval image. On a machine with a
broken docker credential helper, point DOCKER_CONFIG at a clean config first
(see evals/cli.py preflight message).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from evals.runner import run_attempt
from evals.scripted import oracle_solver
from evals.task import load_tasks

IMAGE = "forge-evals:py312"


def _docker_can_run() -> bool:
    if not shutil.which("docker"):
        return False
    inspect = subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True, text=True
    )
    if inspect.returncode != 0:
        return False
    run = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", IMAGE, "true"],
        capture_output=True,
        text=True,
    )
    return run.returncode == 0


pytestmark = pytest.mark.skipif(
    not _docker_can_run(),
    reason=f"docker cannot run {IMAGE} (missing image or broken cred helper)",
)


@pytest.fixture
def sign_task():
    tasks = {t.id: t for t in load_tasks("evals/tasks")}
    return tasks["fix_sign_bug"]


def test_oracle_passes_inside_a_container(sign_task, tmp_path):
    record = run_attempt(
        sign_task,
        oracle_solver,
        model_label="oracle",
        workdir=tmp_path,
        approval_mode="allow",
        use_docker=True,
        docker_image=IMAGE,
    )
    assert record.passed, record.test_output
    #  The grading output must come from the docker backend, not a host shell.
    assert "[docker" in record.test_output


def test_null_fails_inside_a_container(sign_task, tmp_path):
    from evals.scripted import null_solver

    record = run_attempt(
        sign_task,
        null_solver,
        model_label="null",
        workdir=tmp_path,
        approval_mode="allow",
        use_docker=True,
        docker_image=IMAGE,
    )
    #  Nothing was changed, so the hidden tests must fail - in the container.
    assert not record.passed
    assert "[docker" in record.test_output
