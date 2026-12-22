"""Reports: markdown for the terminal and a repo, HTML for a screenshot.

Boilerplate, written once. The numbers come from metrics.py; nothing is
computed here beyond formatting.
"""

from __future__ import annotations

import html
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .metrics import ModelMetrics, format_table
from .runner import SuiteResult


def build_model_metrics(suite: SuiteResult) -> ModelMetrics:
    metrics = ModelMetrics(label=suite.model_label)
    for record in suite.records:
        metrics.add(record.to_metrics())
    return metrics


def markdown_report(suites: Sequence[SuiteResult], ks: Sequence[int] = (1, 3)) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# forge eval report",
        "",
        f"Generated {stamp}",
        "",
        "## Summary",
        "",
    ]

    rows = []
    columns = ["model", "tasks", "attempts", "resolve_rate"]
    for k in ks:
        columns.append(f"pass@{k}")
    columns += ["mean_steps", "mean_tokens", "mean_latency_s", "tool_failure_rate"]

    all_metrics = []
    for suite in suites:
        metrics = build_model_metrics(suite)
        all_metrics.append(metrics)
        summary = metrics.summary(ks)
        row = {"model": metrics.label}
        row.update({c: summary.get(c) for c in columns if c != "model"})
        rows.append(row)

    lines.append("```")
    lines.append(format_table(rows, columns))
    lines.append("```")
    lines.append("")
    lines.append(
        "`resolve_rate` is the share of tasks solved at least once. "
        "`pass@k` is the unbiased estimator over the repeats actually run. "
        "A 95% Wilson interval for the raw success rate is given per model below."
    )
    lines.append("")

    for metrics in all_metrics:
        summary = metrics.summary(ks)
        lines.append(f"## {metrics.label}")
        lines.append("")
        lines.append(
            f"- success rate: {summary['successes']}/{summary['attempts']} "
            f"(95% CI {summary['ci_low']:.2f} - {summary['ci_high']:.2f})"
        )
        lines.append("")
        task_rows = []
        for task_id, task_metrics in sorted(metrics.tasks.items()):
            row = {
                "task": task_id,
                "passed": f"{task_metrics.c}/{task_metrics.n}",
                "mean_steps": task_metrics.mean("steps"),
                "sd_steps": task_metrics.stdev("steps"),
                "mean_tokens": task_metrics.mean("tokens"),
            }
            for k in ks:
                row[f"pass@{k}"] = task_metrics.pass_at(k)
            task_rows.append(row)
        task_columns = ["task", "passed"] + [f"pass@{k}" for k in ks] + [
            "mean_steps", "sd_steps", "mean_tokens",
        ]
        lines.append("```")
        lines.append(format_table(task_rows, task_columns))
        lines.append("```")
        lines.append("")

    lines.append("## Failures")
    lines.append("")
    any_failure = False
    for suite in suites:
        for record in suite.records:
            if record.passed:
                continue
            any_failure = True
            lines.append(
                f"- **{suite.model_label} / {record.task_id} (attempt {record.attempt})** "
                f"- {record.reason}, stopped as `{record.stop_reason}` after {record.steps} steps"
            )
            if record.error:
                lines.append(f"  - error: `{record.error.splitlines()[0][:200]}`")
            tail = [line for line in record.test_output.splitlines() if line.strip()][-3:]
            for line in tail:
                lines.append(f"  - `{line[:160]}`")
    if not any_failure:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>forge eval report</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 15px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;
         margin: 0 auto; max-width: 980px; padding: 2.5rem 1.25rem; }}
  h1 {{ font-size: 1.6rem; margin-bottom: .25rem; }}
  .stamp {{ color: #6b7280; margin-bottom: 2rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: .5rem .7rem; border-bottom: 1px solid #e5e7eb33; }}
  th {{ font-weight: 600; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em; color: #6b7280; }}
  .bar {{ background: #3b82f633; border-radius: 3px; height: 10px; position: relative; min-width: 120px; }}
  .bar > span {{ background: #3b82f6; border-radius: 3px; display: block; height: 100%; }}
  .pass {{ color: #16a34a; }} .fail {{ color: #dc2626; }}
  code {{ background: #8881; padding: .1rem .3rem; border-radius: 3px; font-size: .85em; }}
  details {{ margin: .4rem 0; }}
  summary {{ cursor: pointer; }}
</style>
</head>
<body>
<h1>forge eval report</h1>
<div class="stamp">{stamp}</div>
{body}
</body>
</html>
"""


def html_report(suites: Sequence[SuiteResult], ks: Sequence[int] = (1, 3)) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts: list[str] = ["<h2>Summary</h2>", "<table>"]
    head = ["model", "tasks", "attempts", "resolve rate"] + [f"pass@{k}" for k in ks] + [
        "mean steps", "mean tokens", "mean latency"
    ]
    parts.append("<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>")

    metrics_list = [build_model_metrics(s) for s in suites]
    for metrics in metrics_list:
        summary = metrics.summary(ks)
        rate = summary["resolve_rate"] or 0.0
        cells = [
            html.escape(metrics.label),
            str(summary["tasks"]),
            str(summary["attempts"]),
            f'<div class="bar"><span style="width:{rate * 100:.0f}%"></span></div> {rate:.0%}',
        ]
        for k in ks:
            value = summary.get(f"pass@{k}")
            cells.append("-" if value is None else f"{value:.2f}")
        cells += [
            f"{summary['mean_steps']:.1f}",
            f"{summary['mean_tokens']:.0f}",
            f"{summary['mean_latency_s']:.1f}s",
        ]
        parts.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    parts.append("</table>")

    for suite, metrics in zip(suites, metrics_list):
        parts.append(f"<h2>{html.escape(metrics.label)}</h2><table>")
        parts.append(
            "<tr><th>task</th><th>result</th><th>steps</th><th>stop reason</th><th>detail</th></tr>"
        )
        for record in suite.records:
            status = '<span class="pass">pass</span>' if record.passed else '<span class="fail">fail</span>'
            detail = (
                "<details><summary>test output</summary><pre>"
                + html.escape(record.test_output[:2500])
                + "</pre></details>"
            )
            parts.append(
                "<tr>"
                f"<td>{html.escape(record.task_id)} #{record.attempt}</td>"
                f"<td>{status}</td>"
                f"<td>{record.steps}</td>"
                f"<td><code>{html.escape(record.stop_reason)}</code></td>"
                f"<td>{detail}</td>"
                "</tr>"
            )
        parts.append("</table>")

    return HTML_TEMPLATE.format(stamp=stamp, body="\n".join(parts))


def write_reports(
    suites: Sequence[SuiteResult],
    directory: str | Path,
    *,
    ks: Sequence[int] = (1, 3),
) -> dict[str, Path]:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    paths = {
        "markdown": folder / f"report_{stamp}.md",
        "html": folder / f"report_{stamp}.html",
        "json": folder / f"raw_{stamp}.json",
    }
    paths["markdown"].write_text(markdown_report(suites, ks), encoding="utf-8")
    paths["html"].write_text(html_report(suites, ks), encoding="utf-8")
    paths["json"].write_text(
        json.dumps(
            {s.model_label: [asdict(r) for r in s.records] for s in suites}, indent=2
        ),
        encoding="utf-8",
    )
    #  A stable path so the README can link to something that always exists.
    (folder / "latest.md").write_text(markdown_report(suites, ks), encoding="utf-8")
    (folder / "latest.html").write_text(html_report(suites, ks), encoding="utf-8")
    return paths
