"""Eval harness CLI.

    forge-evals run --models ollama,groq --repeats 3
    forge-evals run --models mock --tasks evals/tasks
    forge-evals trajectory traces/run_xxx.jsonl
    forge-evals list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.config import Config
from agent.providers.base import Provider
from agent.providers.mock import MockProvider
from agent.providers.router import build_provider

from .metrics import pass_at_k
from .report import markdown_report, write_reports
from .runner import AttemptRecord, SuiteResult, analyse_trajectory, run_suite
from .task import Task, load_tasks

DEFAULT_TASK_DIR = Path(__file__).resolve().parent / "tasks"


def _provider_factory(label: str, config: Config):
    """A factory, not an instance: every attempt gets a clean provider."""
    if label in {"mock", "null"}:
        from .scripted import null_solver

        return null_solver
    if label == "oracle":
        from .scripted import oracle_solver

        return oracle_solver

    spec = next((p for p in config.providers if p.name == label), None)
    if spec is None:
        raise SystemExit(
            f"unknown model label {label!r}. Configured: "
            f"{[p.name for p in config.providers]} plus 'null' and 'oracle'"
        )
    if not spec.usable:
        raise SystemExit(
            f"{label!r} is not usable: no API key, or no model id. Check .env."
        )
    return lambda _task: build_provider(spec, config)


def _preflight_docker(image: str) -> None:
    """Fail fast and clearly if --docker was asked for but cannot work."""
    import shutil
    import subprocess

    if not shutil.which("docker"):
        raise SystemExit("--docker needs docker on PATH, and it was not found.")
    probe = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise SystemExit(
            f"--docker needs the image {image!r}, which is not present. Build it:\n"
            f"  docker build -t {image} -f evals/Dockerfile .\n"
            "If your docker uses a broken credential helper, build with a clean "
            "config: DOCKER_CONFIG=$(mktemp -d) with '{}' in config.json."
        )


def cmd_run(args: argparse.Namespace) -> int:
    config = Config.from_env(Path.cwd())
    if args.docker:
        _preflight_docker(args.docker_image)
    tasks = load_tasks(args.tasks)
    if args.only:
        wanted = set(args.only.split(","))
        tasks = [t for t in tasks if t.id in wanted]
    if not tasks:
        print(f"no tasks found in {args.tasks}", file=sys.stderr)
        return 2

    trace_dir = Path(args.trace_dir) if args.trace_dir else None
    suites: list[SuiteResult] = []

    for label in args.models.split(","):
        label = label.strip()
        if not label:
            continue
        factory = _provider_factory(label, config)
        print(f"\n=== {label} : {len(tasks)} tasks x {args.repeats} ===")

        def show(record: AttemptRecord) -> None:
            mark = "pass" if record.passed else "FAIL"
            print(
                f"  [{mark}] {record.task_id} #{record.attempt} "
                f"{record.steps} steps, {record.tokens} tok, "
                f"{record.latency_s:.1f}s, {record.stop_reason}"
                + ("" if record.passed else f"  <- {record.reason}")
            )

        suite = run_suite(
            tasks,
            factory,
            model_label=label,
            repeats=args.repeats,
            trace_dir=trace_dir,
            on_record=show,
            use_docker=args.docker,
            docker_image=args.docker_image,
        )
        suites.append(suite)

    ks = tuple(int(k) for k in args.k.split(","))
    print("\n" + markdown_report(suites, ks))

    if not args.no_report:
        paths = write_reports(suites, args.out, ks=ks)
        print("\nwrote:")
        for kind, path in paths.items():
            print(f"  {kind:<8} {path}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    for task in load_tasks(args.tasks):
        print(
            f"{task.id:<28} {task.difficulty:<8} "
            f"{len(task.files)} files, {len(task.hidden_tests)} hidden tests  "
            f"[{', '.join(task.tags)}]"
        )
        print(f"  {task.instruction.strip().splitlines()[0][:100]}")
    return 0


def cmd_trajectory(args: argparse.Namespace) -> int:
    print(json.dumps(analyse_trajectory(args.trace), indent=2))
    return 0


def cmd_passk(args: argparse.Namespace) -> int:
    print(f"pass@{args.k} with n={args.n}, c={args.c}: {pass_at_k(args.n, args.c, args.k):.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forge-evals", description="Eval harness for forge.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the task set against one or more models.")
    run.add_argument(
        "--models",
        default="null,oracle",
        help="Comma separated: ollama,groq,nvidia,zai plus the null and oracle baselines.",
    )
    run.add_argument("--tasks", default=str(DEFAULT_TASK_DIR))
    run.add_argument("--repeats", type=int, default=1, help="Attempts per task. 3 is the honest minimum.")
    run.add_argument("--only", help="Comma separated task ids to run.")
    run.add_argument("--k", default="1", help="Comma separated k values for pass@k.")
    run.add_argument("--out", default="evals/reports")
    run.add_argument("--trace-dir", default="traces")
    run.add_argument("--no-report", action="store_true")
    run.add_argument(
        "--docker",
        action="store_true",
        help="Run each task's commands and grading in a fresh, network-less "
        "container. Needs the image built: "
        "docker build -t forge-evals:py312 -f evals/Dockerfile .",
    )
    run.add_argument(
        "--docker-image",
        default="forge-evals:py312",
        help="Image for --docker. Must contain pytest (see evals/Dockerfile).",
    )
    run.set_defaults(func=cmd_run)

    listing = sub.add_parser("list", help="List the tasks.")
    listing.add_argument("--tasks", default=str(DEFAULT_TASK_DIR))
    listing.set_defaults(func=cmd_list)

    traj = sub.add_parser("trajectory", help="Analyse one run's trace file.")
    traj.add_argument("trace")
    traj.set_defaults(func=cmd_trajectory)

    passk = sub.add_parser("passk", help="Compute pass@k by hand.")
    passk.add_argument("n", type=int)
    passk.add_argument("c", type=int)
    passk.add_argument("k", type=int)
    passk.set_defaults(func=cmd_passk)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
