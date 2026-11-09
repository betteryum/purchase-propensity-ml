#!/usr/bin/env python3
"""Build deterministic, accessible Phase 5 result figures from frozen evidence."""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

SVG_STYLE = """
text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
.title { font-size: 26px; font-weight: 700; fill: #161616; }
.subtitle { font-size: 15px; fill: #525252; }
.label { font-size: 15px; fill: #161616; }
.small { font-size: 13px; fill: #525252; }
.value { font-size: 14px; font-weight: 600; fill: #161616; }
.axis { stroke: #8d8d8d; stroke-width: 1; }
.grid { stroke: #e0e0e0; stroke-width: 1; }
""".strip()


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _svg_document(
    *,
    width: int,
    height: int,
    title: str,
    description: str,
    body: list[str],
) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="chart-title chart-description">'
        ),
        f'  <title id="chart-title">{_escape(title)}</title>',
        f'  <desc id="chart-description">{_escape(description)}</desc>',
        f"  <style>{SVG_STYLE}</style>",
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        *body,
        "</svg>",
        "",
    ]
    return "\n".join(lines)


def _validation_chart(manifest: dict[str, Any]) -> str:
    models = manifest["validation"]["model_comparison"]
    colors = ["#6f6f6f", "#0072b2", "#d55e00", "#009e73"]
    width, height = 1100, 600
    body = [
        '  <text x="55" y="48" class="title">Validation model comparison</text>',
        (
            '  <text x="55" y="76" class="subtitle">Model selection used '
            "validation only; higher is better in both panels.</text>"
        ),
    ]

    panels = [
        (55, 0.07, "Average precision", "AP"),
        (580, 32.0, "Within-cutoff Lift@1%", "Lift"),
    ]
    for panel_x, maximum, heading, key in panels:
        body.append(f'  <text x="{panel_x}" y="125" class="label">{heading}</text>')
        chart_x = panel_x + 150
        chart_width = 320
        for tick in range(5):
            tick_value = maximum * tick / 4
            tick_x = chart_x + chart_width * tick / 4
            body.extend(
                [
                    (
                        f'  <line x1="{tick_x:.1f}" y1="145" '
                        f'x2="{tick_x:.1f}" y2="485" class="grid"/>'
                    ),
                    (
                        f'  <text x="{tick_x:.1f}" y="510" '
                        f'text-anchor="middle" class="small">'
                        f"{tick_value:.3f}</text>"
                    ),
                ]
            )
        for index, (model, color) in enumerate(zip(models, colors, strict=True)):
            y = 170 + index * 78
            value = model["average_precision"] if key == "AP" else model["lift_at_1pct"]
            bar_width = chart_width * value / maximum
            display = f"{value:.4f}" if key == "AP" else f"{value:.2f}×"
            body.extend(
                [
                    (
                        f'  <text x="{panel_x}" y="{y + 23}" class="label">'
                        f"{_escape(model['model'])}</text>"
                    ),
                    (
                        f'  <rect x="{chart_x}" y="{y}" width="{bar_width:.1f}" '
                        f'height="32" rx="2" fill="{color}"/>'
                    ),
                    (
                        f'  <text x="{chart_x + bar_width + 8:.1f}" '
                        f'y="{y + 22}" class="value">{display}</text>'
                    ),
                ]
            )
    body.append(
        '  <text x="55" y="565" class="small">Source: committed validation '
        "scorecards. Frozen R4 was selected before locked-test access.</text>"
    )
    description = (
        "Two horizontal-bar panels compare four validation models. Frozen R4 has "
        "the highest average precision at 0.0634 and Lift at one percent at "
        "30.00. Logistic is second on average precision. Default LightGBM "
        "underperforms Logistic."
    )
    return _svg_document(
        width=width,
        height=height,
        title="Validation model comparison",
        description=description,
        body=body,
    )


def _format_interval_value(value: float) -> str:
    absolute = abs(value)
    if absolute >= 1:
        return f"{value:+.3f}"
    if absolute >= 0.001:
        return f"{value:+.4f}"
    return f"{value:+.6f}"


def _bootstrap_chart(manifest: dict[str, Any]) -> str:
    metrics = manifest["robustness"]["paired_visitor_bootstrap"]["metrics"]
    width, height = 1150, 780
    body = [
        (
            '  <text x="55" y="48" class="title">Paired visitor-bootstrap '
            "uncertainty</text>"
        ),
        (
            '  <text x="55" y="76" class="subtitle">R4 minus Logistic; '
            "each row has its own metric scale. Intervals are 95% percentiles.</text>"
        ),
    ]
    plot_x, plot_width = 330, 730
    for index, metric in enumerate(metrics):
        y = 145 + index * 112
        lower = float(metric["lower"])
        upper = float(metric["upper"])
        observed = float(metric["observed"])
        span_low = min(lower, 0.0)
        span_high = max(upper, 0.0)
        padding = max((span_high - span_low) * 0.12, 1e-8)
        axis_low = span_low - padding
        axis_high = span_high + padding

        def x_position(
            value: float,
            low: float = axis_low,
            high: float = axis_high,
        ) -> float:
            return plot_x + plot_width * (value - low) / (high - low)

        lower_x = x_position(lower)
        upper_x = x_position(upper)
        observed_x = x_position(observed)
        zero_x = x_position(0.0)
        status = "includes 0" if metric["includes_zero"] else "excludes 0"
        point_color = "#d55e00" if metric["includes_zero"] else "#0072b2"
        favorable = metric["favorable_direction"]
        body.extend(
            [
                (
                    f'  <text x="55" y="{y - 8}" class="label">'
                    f"{_escape(metric['metric'])}</text>"
                ),
                (
                    f'  <text x="55" y="{y + 18}" class="small">'
                    f"{status}; {favorable} favors R4</text>"
                ),
                (
                    f'  <line x1="{plot_x}" y1="{y}" x2="{plot_x + plot_width}" '
                    f'y2="{y}" class="grid"/>'
                ),
                (
                    f'  <line x1="{zero_x:.1f}" y1="{y - 35}" '
                    f'x2="{zero_x:.1f}" y2="{y + 35}" stroke="#525252" '
                    'stroke-dasharray="4 4"/>'
                ),
                (
                    f'  <line x1="{lower_x:.1f}" y1="{y}" '
                    f'x2="{upper_x:.1f}" y2="{y}" stroke="#161616" '
                    'stroke-width="4"/>'
                ),
                (
                    f'  <line x1="{lower_x:.1f}" y1="{y - 10}" '
                    f'x2="{lower_x:.1f}" y2="{y + 10}" stroke="#161616"/>'
                ),
                (
                    f'  <line x1="{upper_x:.1f}" y1="{y - 10}" '
                    f'x2="{upper_x:.1f}" y2="{y + 10}" stroke="#161616"/>'
                ),
                (
                    f'  <circle cx="{observed_x:.1f}" cy="{y}" r="8" '
                    f'fill="{point_color}" stroke="#161616" stroke-width="1"/>'
                ),
                (
                    f'  <text x="{lower_x:.1f}" y="{y + 48}" '
                    f'text-anchor="middle" class="small">'
                    f"{_format_interval_value(lower)}</text>"
                ),
                (
                    f'  <text x="{observed_x:.1f}" y="{y + 48}" '
                    f'text-anchor="middle" class="value">point '
                    f"{_format_interval_value(observed)}</text>"
                ),
                (
                    f'  <text x="{upper_x:.1f}" y="{y + 48}" '
                    f'text-anchor="middle" class="small">'
                    f"{_format_interval_value(upper)}</text>"
                ),
            ]
        )
    body.append(
        '  <text x="55" y="740" class="small">2,000 paired resamples; '
        "visitor ID is the cluster unit. Orange marks intervals that include zero.</text>"
    )
    description = (
        "Five small-multiple interval plots show R4 minus Logistic validation "
        "differences. Lift at one percent and log loss intervals exclude zero. "
        "Average precision, Brier score, and weekly-minimum Lift intervals include "
        "zero. Negative differences favor R4 for log loss and Brier score."
    )
    return _svg_document(
        width=width,
        height=height,
        title="Paired visitor-bootstrap uncertainty",
        description=description,
        body=body,
    )


def _rolling_chart(manifest: dict[str, Any]) -> str:
    rolling = manifest["robustness"]["rolling_origin"]
    weeks = rolling["weekly_lift_at_1pct"]
    width, height = 1250, 750
    left, right, baseline = 75, 40, 330
    plot_width = width - left - right
    scale = 17.0
    bar_width = plot_width / len(weeks) * 0.62
    body = [
        (
            '  <text x="55" y="48" class="title">Rolling-origin weekly '
            "Lift@1% difference</text>"
        ),
        (
            '  <text x="55" y="76" class="subtitle">R4 minus Logistic on '
            "16 train-period weeks; positive values favor R4.</text>"
        ),
        (
            f'  <line x1="{left}" y1="{baseline}" x2="{width - right}" '
            f'y2="{baseline}" stroke="#161616" stroke-width="1.5"/>'
        ),
    ]
    for value in [-5, 0, 5, 10]:
        y = baseline - value * scale
        body.extend(
            [
                (
                    f'  <line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
                    f'y2="{y:.1f}" class="grid"/>'
                ),
                (
                    f'  <text x="{left - 12}" y="{y + 5:.1f}" '
                    f'text-anchor="end" class="small">{value:+d}×</text>'
                ),
            ]
        )
    for index, week in enumerate(weeks):
        delta = float(week["delta"])
        center_x = left + plot_width * (index + 0.5) / len(weeks)
        height_px = abs(delta) * scale
        y = baseline - height_px if delta >= 0 else baseline
        if delta > 1e-12:
            color, status = "#0072b2", "higher"
        elif delta < -1e-12:
            color, status = "#d55e00", "lower"
        else:
            color, status = "#6f6f6f", "equal"
            height_px = 3
            y = baseline - 1.5
        label_y = y - 8 if delta >= 0 else y + height_px + 18
        body.extend(
            [
                (
                    f'  <rect x="{center_x - bar_width / 2:.1f}" '
                    f'y="{y:.1f}" width="{bar_width:.1f}" '
                    f'height="{height_px:.1f}" fill="{color}"/>'
                ),
                (
                    f'  <text x="{center_x:.1f}" y="{label_y:.1f}" '
                    f'text-anchor="middle" class="small">{delta:+.1f}</text>'
                ),
                (
                    f'  <text x="{center_x:.1f}" y="490" text-anchor="end" '
                    f'transform="rotate(-55 {center_x:.1f} 490)" class="small">'
                    f"{_escape(week['cutoff'])}</text>"
                ),
                (
                    f"  <title>{_escape(week['cutoff'])}: R4 {status}, "
                    f"difference {delta:+.3f}</title>"
                ),
            ]
        )
    body.extend(
        [
            (
                '  <text x="55" y="650" class="label">13 weeks higher · '
                "1 equal · 2 lower</text>"
            ),
            (
                '  <text x="55" y="690" class="small">The four folds share '
                "expanding history and are not independent future samples.</text>"
            ),
        ]
    )
    description = (
        "A sixteen-bar chart shows weekly differences in Lift at one percent. "
        "R4 is higher in thirteen weeks, equal in one, and lower in two. The "
        "largest loss is on 2016-12-19 at minus 6.25 Lift points."
    )
    return _svg_document(
        width=width,
        height=height,
        title="Rolling-origin weekly Lift at one percent difference",
        description=description,
        body=body,
    )


def build_outputs(manifest: dict[str, Any]) -> dict[str, str]:
    """Return the deterministic output filename-to-content mapping."""
    return {
        "validation-model-comparison.svg": _validation_chart(manifest),
        "bootstrap-uncertainty.svg": _bootstrap_chart(manifest),
        "rolling-weekly-lift-delta.svg": _rolling_chart(manifest),
    }


def _find_repository_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate repository root from current directory")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        help="Repository root; defaults to the nearest parent with pyproject.toml.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Manifest path; defaults to reports/phase5/results_manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to docs/assets/results.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if committed figures differ from deterministic output.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    root = (args.repo_root or _find_repository_root(Path.cwd())).resolve()
    manifest_path = args.manifest or root / "reports/phase5/results_manifest.json"
    output_dir = args.output_dir or root / "docs/assets/results"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = build_outputs(manifest)
    failures: list[str] = []

    if args.check:
        for filename, expected in outputs.items():
            path = output_dir / filename
            if not path.is_file():
                failures.append(f"missing: {path}")
            elif path.read_text(encoding="utf-8") != expected:
                failures.append(f"stale: {path}")
        if failures:
            for failure in failures:
                print(f"FAIL: {failure}")
            print("PHASE5_RESULTS_FIGURES=FAIL")
            return 1
        print("PHASE5_RESULTS_FIGURES=PASS")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in outputs.items():
        path = output_dir / filename
        path.write_text(content, encoding="utf-8")
        print(f"WROTE={path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
