"""Plot the change in loss as a function of the assumed underforecast penalty."""

import json
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from .models import ROOT


def change(ref, other, weight):
    def loss(row):
        return row["over"] + weight * row["under"]

    return 100 * (loss(other) / loss(ref) - 1)


def draw(results: Path, out: Path):
    metadata = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    if (metadata["baseline"], metadata["challenger"]) != ("mean4", "elastic"):
        raise ValueError("Revisit chart labels for a new model pair.")
    ref, other = (metadata["test"][model] for model in ("mean4", "elastic"))
    cutoff = (ref["over"] - other["over"]) / (other["under"] - ref["under"])
    if not isfinite(cutoff) or not 0.5 < cutoff < 3:
        raise ValueError("Crossing outside the displayed range.")

    def x(w):
        return 85 + (w - 0.5) * 316

    def y(delta):
        return 189 - 4.6 * delta

    def text(xpos, ypos, s, size=15, anchor="start", color="#486272", bold=400):
        parts.append(
            f'<text x="{xpos:.1f}" y="{ypos:.1f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}">{s}</text>'
        )

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 950 406" font-family="Arial, sans-serif" role="img">',
        "<title>Bagged Elastic Net versus the four-week average at different penalty ratios</title>",
        '<rect width="950" height="406" rx="12" fill="#f5f7f5"/>',
    ]
    text(40, 40, "When does the four-week average win?", 27, color="#153b43", bold=700)
    text(40, 68, "Change in weighted loss for bagged Elastic Net relative to the average", 17)
    for tick in [-30, -20, -10, 0, 10, 20]:
        shade = "#467477" if tick == 0 else "#d2deda"
        parts.append(f'<path d="M85 {y(tick)} H875" stroke="{shade}" stroke-width="1.4"/>')
        text(71, y(tick) + 5, f"{tick}%", 14, "end")
    for i in range(1, 7):
        text(x(i / 2), 354, f"{i / 2:.1f}×", 14, "middle")
    text(
        480,
        386,
        "Penalty for predicting one unit too few, relative to one unit too many",
        16,
        "middle",
    )
    for left, right, ink in ((0.5, cutoff, "#007668"), (cutoff, 3.0, "#ab491d")):
        line = " ".join(
            f"{x(w):.2f},{y(change(ref, other, w)):.2f}"
            for w in (left + (right - left) * i / 100 for i in range(101))
        )
        parts.append(f'<polyline points="{line}" stroke="{ink}" fill="none" stroke-width="4"/>')
    for w, ink in [(1, "#007668"), (cutoff, "#153b43"), (2, "#ab491d")]:
        delta = change(ref, other, w)
        parts.append(
            f'<circle cx="{x(w):.2f}" cy="{y(delta):.2f}" r="6" stroke="white" stroke-width="2" fill="{ink}"/>'
        )
        label = f"{w:.2f}× break-even" if w == cutoff else f"{delta:+.2f}% at {w}×"
        text(
            x(w) + (12 if w <= cutoff else -8),
            y(delta) + (26 if w <= cutoff else -18),
            label,
            16,
            "start" if w <= cutoff else "end",
            ink,
            700,
        )
    text(876, 245, "Lower favors Elastic Net", 15, "end", "#007668", 700)
    text(87, 126, "Higher favors the four-week average", 15, "start", "#ab491d", 700)
    parts.append("</svg>")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, default=ROOT / "docs/penalty.svg")
    options = cli.parse_args()
    draw(options.results, options.out)
