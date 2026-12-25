"""Draw the documentation's charts from the measurements committed in docs/v2/data.

Every number on a chart comes from a tracked file, so a chart can be checked against its source and rebuilt:

* ``training-curve.svg``   from ``first-native-run-train-log.jsonl`` (the run in docs/v2/first-native-run.md)
* ``speed-vs-v1.svg``      from ``performance-2026-12-25.json`` (docs/v2/PERFORMANCE.md)
* ``gemm-by-isa.svg``      from ``performance-2026-12-25.json``
* ``training-throughput.svg`` from ``bf16-2026-12-25.json`` (float32 and bf16, native and PyTorch, one sitting)
* ``decode-ceilings.svg``  from ``planner-0.87b-context2048-batch1.json`` (``chakaso-rs kv-plan --json`` output;
  computed bounds, and the chart says so)

Colours are the validated categorical slots of the dataviz reference palette (blue, orange, aqua: worst adjacent
CVD dE 12.6). Every series carries a text label as well as its colour.

    python scripts/make_doc_charts.py          # needs matplotlib
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "v2" / "data"
OUT = ROOT / "docs" / "assets" / "charts"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": TEXT,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": "chakaso-docs",
    }
)


def title(fig: plt.Figure, main: str, sub: str) -> None:
    fig.text(0.012, 0.965, main, fontsize=13, fontweight="bold", color=TEXT, va="top")
    fig.text(0.012, 0.905, sub, fontsize=9.5, color=MUTED, va="top")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/make_doc_charts.py"})
    plt.close(fig)


def training_curve() -> None:
    rows = [
        json.loads(line)
        for line in (DATA / "first-native-run-train-log.jsonl").read_text().splitlines()
    ]
    train = [(r["step"], r["loss"]) for r in rows if "loss" in r]
    val = [
        (r["evaluation"]["step"], r["evaluation"]["loss_nats"]) for r in rows if "evaluation" in r
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    fig.subplots_adjust(left=0.08, right=0.8, top=0.8, bottom=0.13)
    ax.plot(*zip(*train, strict=True), color=BLUE, linewidth=2, solid_capstyle="round")
    ax.plot(
        *zip(*val, strict=True),
        color=ORANGE,
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    ax.annotate(
        f"training batch  {train[-1][1]:.2f}",
        train[-1],
        xytext=(8, -4),
        textcoords="offset points",
        color=TEXT,
        fontsize=9.5,
        va="center",
    )
    ax.annotate(
        f"held-out  {val[-1][1]:.2f}",
        val[-1],
        xytext=(8, 6),
        textcoords="offset points",
        color=TEXT,
        fontsize=9.5,
        va="center",
    )
    ax.annotate(
        f"{val[0][1]:.2f} at step 0\n(ln 4096 = 8.32)",
        val[0],
        xytext=(14, -6),
        textcoords="offset points",
        color=MUTED,
        fontsize=9,
    )
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy, nats per token")
    ax.set_xlim(0, 1000)
    ax.set_ylim(2.5, 8.8)
    title(
        fig,
        "First native training run",
        "3.0M-parameter decoder (2 kv heads) on this repository's Markdown, batch 32 x 256, 1,000 steps, 4 CPU threads",
    )
    save(fig, "training-curve.svg")


def speed_vs_v1() -> None:
    perf = json.loads((DATA / "performance-2026-12-25.json").read_text())
    bf16 = json.loads((DATA / "bf16-2026-12-25.json").read_text())["training_tokens_per_second"]

    def span(native: list[float], reference: list[float]) -> tuple[float, float]:
        return min(native) / max(reference), max(native) / min(reference)

    tok = perf["tokenizer_seconds"]
    rows = [
        (
            "Tokenizer encode",
            *(
                2
                * [
                    tok["encode_868420_characters"]["python_v1"]
                    / tok["encode_868420_characters"]["native_including_process_start"]
                ]
            ),
        ),
        (
            "Tokenizer fit",
            *(
                2
                * [
                    tok["fit_1024_identifiers"]["python_v1"]
                    / tok["fit_1024_identifiers"]["native_including_process_start"]
                ]
            ),
        ),
        (
            "Cached decode",
            *span(
                perf["decode_tokens_per_second"]["native_f32_cache"],
                perf["decode_tokens_per_second"]["pytorch"],
            ),
        ),
        (
            "Prefill",
            *span(
                perf["prefill_tokens_per_second"]["native"],
                perf["prefill_tokens_per_second"]["pytorch"],
            ),
        ),
        (
            "Training, float32",
            *span(
                perf["training_tokens_per_second"]["native"],
                perf["training_tokens_per_second"]["pytorch"],
            ),
        ),
        (
            "Training, bf16 on AMX",
            *span(bf16["native_bf16_amx"], bf16["pytorch_fp32"]),
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.16)
    ax.set_xscale("log")
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.text(1.03, -0.45, "same speed as v1", color=MUTED, fontsize=9, va="center")
    for i, (_name, low, high) in enumerate(reversed(rows)):
        colour = BLUE if low >= 1 else ORANGE
        ax.plot([low, high], [i, i], color=colour, linewidth=6, solid_capstyle="round")
        label = f"{low:.1f}x" if abs(high - low) < 0.05 else f"{low:.2f}x to {high:.2f}x"
        ax.text(high * 1.12, i, label, va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.8, len(rows) - 0.5)
    ax.set_xlim(0.3, 40)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5x", "1x", "2x", "5x", "10x", "20x"])
    ax.set_xlabel(
        "v2 native speed divided by v1 (PyTorch / Python) speed; bar = range over repeated runs"
    )
    title(
        fig,
        "Native core against v1, same machine",
        "Right of the line (blue) is faster, left (orange) is slower. 4 vCPU Xeon, reference model, measured 2026-12-25",
    )
    save(fig, "speed-vs-v1.svg")


def gemm_by_isa() -> None:
    g = json.loads((DATA / "performance-2026-12-25.json").read_text())["gemm_single_thread_gflops"]
    shapes = g["shapes"]
    series = [("avx512", BLUE), ("avx2", ORANGE), ("generic (SSE2)", AQUA)]
    keys = ["avx512", "avx2", "generic"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    fig.subplots_adjust(left=0.3, right=0.97, top=0.74, bottom=0.13)
    height = 0.24
    for s, ((label, colour), key) in enumerate(zip(series, keys, strict=True)):
        ys = [len(shapes) - 1 - i + (1 - s) * (height + 0.03) for i in range(len(shapes))]
        ax.barh(
            ys, g[key], height=height, color=colour, label=label, edgecolor="white", linewidth=1
        )
        for y, value in zip(ys, g[key], strict=True):
            ax.text(value + 0.8, y, f"{value:.0f}", va="center", fontsize=8.5, color=TEXT)
    names = [
        "512 x 512 x 512",
        "512 x 512 x 512 (B transposed)",
        "2048 x 4096 x 256 (head)",
        "256 x 256 x 2048 (dW)",
    ]
    ax.set_yticks(range(len(shapes)), list(reversed(names)))
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("GFLOP/s, one thread")
    ax.set_xlim(0, 75)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
    title(
        fig,
        "One binary, three GEMM builds, chosen at run time",
        "Single-thread GFLOP/s of each build for M x N x K shapes on the same 4 vCPU Xeon; the dispatcher picks avx512 here",
    )
    save(fig, "gemm-by-isa.svg")


def training_throughput() -> None:
    t = json.loads((DATA / "bf16-2026-12-25.json").read_text())["training_tokens_per_second"]
    rows = [
        ("Native, float32", t["native_fp32"], BLUE),
        ("Native, bf16 on AMX", t["native_bf16_amx"], BLUE),
        ("PyTorch, float32", t["pytorch_fp32"], ORANGE),
        ("PyTorch, bf16 autocast", t["pytorch_bf16_autocast"], ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.72, bottom=0.17)
    for i, (_name, values, colour) in enumerate(reversed(rows)):
        low, high = min(values), max(values)
        ax.plot([low, high], [i, i], color=colour, linewidth=7, solid_capstyle="round")
        ax.text(high + 250, i, f"{low:,} to {high:,}", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 16500)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("training tokens per second, batch 32 x 256 (range over 3 runs)")
    title(
        fig,
        "Training throughput by precision, same machine and sitting",
        "Reference model (3.4M parameters), 4 vCPU Xeon with AMX, 2026-12-25. Blue: native v2. Orange: PyTorch 2.16.",
    )
    save(fig, "training-throughput.svg")


def decode_ceilings() -> None:
    plan = json.loads((DATA / "planner-0.87b-context2048-batch1.json").read_text())
    rows = [
        (d["device"]["name"], d["roofline"]["decode_tokens_per_second"], d["device"]["confirmed"])
        for d in plan["devices"]
        if d["device"]["kind"] != "memory"
    ]
    short = {
        "Xeon 6980P (Granite Rapids, 128 P-cores), one socket": "Xeon 6980P, one socket",
        "EPYC 9965 (Turin Dense, Zen 5c, 192 cores), one socket": "EPYC 9965, one socket",
        "Graviton4 (96 cores), one socket": "Graviton4, one socket",
        "M4 Max (40-core GPU, unified memory)": "Apple M4 Max",
        "M3 Ultra (unified memory)": "Apple M3 Ultra",
    }
    rows = [(short.get(n, n), v, c) for n, v, c in rows]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    fig.subplots_adjust(left=0.36, right=0.97, top=0.84, bottom=0.13)
    for i, (_name, value, confirmed) in enumerate(rows):
        ax.barh(i, value, height=0.62, color=BLUE if confirmed else "#9dc8f7")
        ax.text(
            value + 60,
            i,
            f"{value:,.0f}" + ("" if confirmed else "  (figures unconfirmed)"),
            va="center",
            fontsize=8.5,
            color=TEXT if confirmed else MUTED,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 6500)
    ax.set_xlabel(
        "decode tokens per second, upper bound\n(batch 1, context 2,048, bf16 weights, int8 KV cache)"
    )
    title(
        fig,
        "Computed decode ceilings for a 0.87B-parameter configuration",
        "chakaso-rs kv-plan from catalogued peak bandwidth. A planning bound, not a measurement;\n"
        "this configuration has not been trained.",
    )
    save(fig, "decode-ceilings.svg")


def main() -> int:
    training_curve()
    speed_vs_v1()
    gemm_by_isa()
    training_throughput()
    decode_ceilings()
    for path in sorted(OUT.glob("*.svg")):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
