"""MiniMax-M3.1-Flash agentic Pareto: InferenceX (GB300 Dynamo vLLM, B300 SGLang, MI355X vLLM)
against ATOMesh 1P2D (PP4 prefill + 2x TP4 or 2x DEP4 decode), styled after
Jasen2201/ATOM docs/kimi_k3_inferencex_pareto.md (plot_inferencex_kimi_k3_pareto.py).
InferenceX rows come from https://inferencex.semianalysis.com/api/v1/benchmarks?model=MiniMax-M3.1-Flash
(saved as m31_MiniMax-M3.1-Flash.json). y = tput_per_gpu (total tok/s / all chips),
x = p90_intvty (= 1 / p90 TPOT) or p90_e2e_norm_intvty. ATOMesh points use the same definitions."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "m31_MiniMax-M3.1-Flash.json"

SERIES = [
    {"key": "gb300_dynamo-vllm", "name": "GB300 NVL72 (Dynamo vLLM)", "color": "#81a833"},
    {"key": "b300_sglang", "name": "B300 (SGLang)", "color": "#007c34"},
    {"key": "mi355x_vllm", "name": "MI355X (vLLM)", "color": "#c2410c"},
    {"key": "mi355x_vllm-disagg", "name": "MI355X (vLLM Disagg)", "color": "#9a3412"},
]
# ATOMesh 1P2D, AgentX c240, one hour (subwindow 0-3600), 12 GPUs (prefill PP4 + 2 decodes x 4).
# itl = 1000 / P90 TPOT (ms); e2e = P90 E2E-norm interactivity; y = CI tok/s/GPU.
STARS = [
    {"name": "MI355X ATOMesh 1P2D, decode TP4", "label": "1P2D PP4 + 2xTP4  C240",
     "color": "#2563eb", "itl": 1000 / 6.5538, "e2e": 46.0292, "y": 125717.46},
    {"name": "MI355X ATOMesh 1P2D, decode DEP4", "label": "1P2D PP4 + 2xDEP4  C240",
     "color": "#7c3aed", "itl": 1000 / 6.5241, "e2e": 53.3248, "y": 124535.52},
]


def config_segment(tp, ep, dp):
    if ep > 1 and tp == ep:
        return f"{'DEP' if dp else 'TEP'}{tp}"
    if ep <= 1:
        return f"{'DPATP' if dp else 'TP'}{tp}"
    return f"{'DPAEP' if dp else 'EP'}{ep}"


def point_label(r):
    if not r["disagg"]:
        return config_segment(r["decode_tp"], r["decode_ep"], r["decode_dp_attention"])
    p = f"{max(r['prefill_num_workers'], 1)}x{config_segment(r['prefill_tp'], r['prefill_ep'], r['prefill_dp_attention'])}"
    d = f"{max(r['decode_num_workers'], 1)}x{config_segment(r['decode_tp'], r['decode_ep'], r['decode_dp_attention'])}"
    return f"{p}+{d}"


def series_key(r):
    k = f"{r['hardware']}_{r['framework']}"
    if r["framework"] == "vllm" and r["disagg"]:
        k += "-disagg"
    return k


def load_rows(x_metric):
    rows = []
    for r in json.load(open(DATA)):
        m = r["metrics"]
        if m.get(x_metric) is None or m.get("tput_per_gpu") is None:
            continue
        rows.append({"Hardware Key": series_key(r), "Concurrency": r["conc"], "x": float(m[x_metric]),
                     "y": float(m["tput_per_gpu"]), "label": point_label(r), "date": r["date"]})
    return rows


BG = "#eaebec"
PLOT_BG = "#f4f5f6"
GRID = "#d5d6d8"
TEXT = "#1b1c1d"
MUTED = "#5c5f63"


def pareto_max_xy(points: list[dict]) -> list[dict]:
    """Upper-right Pareto: maximize interactivity and throughput."""
    ordered = sorted(points, key=lambda p: (p["x"], -p["y"]), reverse=True)
    front: list[dict] = []
    best_y = -math.inf
    for point in ordered:
        if point["y"] > best_y:
            front.append(point)
            best_y = point["y"]
    front.reverse()
    return front


def monotone_curve(xs: np.ndarray, ys: np.ndarray, n: int = 240) -> tuple[np.ndarray, np.ndarray]:
    if len(xs) == 1:
        return xs, ys
    if len(xs) == 2:
        t = np.linspace(0, 1, n)
        return xs[0] + t * (xs[1] - xs[0]), ys[0] + t * (ys[1] - ys[0])
    spline = PchipInterpolator(xs, ys)
    dense_x = np.linspace(xs[0], xs[-1], n)
    return dense_x, spline(dense_x)


def label_offset(series_key, index, n_points, label=""):
    pattern = [(0, 12), (-6, -16), (8, 12), (-10, 10), (6, -14)]
    return pattern[index % len(pattern)]


def draw_chart(
    rows: list[dict],
    *,
    title: str,
    x_label: str,
    x_max: float,
    x_step: int,
    y_max: float,
    y_step: int,
    out_path: Path,
    series: list[dict],
    tag_anchors: dict[str, tuple[float, float]],
    stars: list[dict] | None = None,
    updated: str = "",
    footer: str = "",
    note: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(16, 9.9), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PLOT_BG)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_xticks(np.arange(0, x_max + 0.1, x_step))
    y_ticks = np.arange(0, y_max + 0.1, y_step)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(["0" if tick == 0 else f"{int(tick / 1000)}k" for tick in y_ticks])
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#c9cacd")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.set_xlabel(x_label, fontsize=12, color=TEXT, labelpad=10)
    ax.set_ylabel("Token Throughput per Chip (tok/s/chip)", fontsize=12, color=TEXT, labelpad=10)

    fig.text(0.07, 0.965, title, ha="left", va="top", fontsize=14.5, fontweight="bold", color=TEXT)
    fig.text(
        0.07,
        0.932,
        updated,
        ha="left",
        va="top",
        fontsize=9,
        color=MUTED,
    )
    ax.text(
        0.50,
        0.52,
        "semianalysis",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=42,
        color="#9aa0a6",
        alpha=0.16,
        fontstyle="italic",
        zorder=1,
    )

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["Hardware Key"], []).append(row)

    for item in series:
        points = grouped.get(item["key"], [])
        # ATOMesh frontier is pre-selected on itl; keep the same points on both charts.
        if item["key"] == "atomesh_pd":
            front = sorted(points, key=lambda p: p["x"])
        else:
            front = pareto_max_xy(points)
        if not front:
            continue
        xs = np.array([p["x"] for p in front], dtype=float)
        ys = np.array([p["y"] for p in front], dtype=float)
        cx, cy = monotone_curve(xs, ys)
        linewidth = float(item.get("linewidth", 2.6))
        marker_size = float(item.get("marker_size", 46))
        ax.plot(
            cx,
            cy,
            color=item["color"],
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=4 if item["key"] == "atomesh_pd" else 3,
        )
        ax.scatter(
            xs,
            ys,
            s=marker_size,
            facecolors="#f7f8f8",
            edgecolors=item["color"],
            linewidths=2.1 if item["key"] == "atomesh_pd" else 1.8,
            zorder=6 if item["key"] == "atomesh_pd" else 5,
        )
        seen_labels: set[str] = set()
        for index, point in enumerate(front):
            label = point["label"]
            # Repeat identical labels only at the ends of a run, matching the screenshot density.
            if label in seen_labels and 0 < index < len(front) - 1 and front[index - 1]["label"] == label:
                continue
            seen_labels.add(label)
            dx, dy = label_offset(item["key"], index, len(front), label)
            if dx >= 8:
                ha = "left"
            elif dx <= -8:
                ha = "right"
            else:
                ha = "center"
            ax.annotate(
                label,
                (point["x"], point["y"]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                ha=ha,
                zorder=6,
            )
        tag_x, tag_y = tag_anchors.get(item["key"], (xs[len(xs) // 2], ys[len(ys) // 2]))
        ax.annotate(
            item["name"],
            (tag_x, tag_y),
            textcoords="offset points",
            xytext=(8, -2),
            fontsize=8,
            fontweight="bold",
            color="white",
            ha="left",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": item["color"],
                "edgecolor": "none",
                "alpha": 0.95,
            },
            zorder=7,
        )

    for star in stars or []:
        ax.scatter([star["x"]], [star["y"]], s=420, marker="*", facecolors=star["color"],
                   edgecolors="#111111", linewidths=0.7, zorder=8)
        ax.annotate(star["label"], (star["x"], star["y"]), textcoords="offset points",
                    xytext=star["label_offset"], fontsize=8.5, fontweight="bold", color="#111111",
                    ha=star.get("ha", "left"), va="center", zorder=8,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": star["color"]},
                    arrowprops={"arrowstyle": "-", "color": star["color"], "linewidth": 1.2, "shrinkB": 9}
                    if star.get("arrow") else None)
    if note:
        ax.text(0.01, 0.99, note, transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
                color=MUTED, zorder=9)

    legend_handles = [
        Line2D([0], [0], color=item["color"], linewidth=2.4, label=item["name"])
        for item in series
    ]
    for star in stars or []:
        legend_handles.append(Line2D([0], [0], color=star["color"], marker="*", markersize=14,
                                     linestyle="None", label=star["name"]))
    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        fancybox=True,
        borderpad=0.7,
        fontsize=8.5,
        labelcolor=TEXT,
        handlelength=1.8,
    )
    frame = legend.get_frame()
    frame.set_facecolor("#eceeef")
    frame.set_edgecolor("#c5c7ca")
    frame.set_linewidth(0.8)
    frame.set_alpha(0.96)

    fig.text(
        0.5,
        0.012,
        footer,
        ha="center",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.085)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"wrote {out_path}")


def dump(rows, title):
    print(f"\n=== {title} ===")
    g = {}
    for r in rows:
        g.setdefault(r["Hardware Key"], []).append(r)
    for s in SERIES:
        print(s["name"])
        for p in pareto_max_xy(g.get(s["key"], [])):
            print(f"  x={p['x']:.1f} y={p['y']:.0f} {p['label']} C{p['Concurrency']} {p['date']}")


def main():
    dates = sorted({r["date"] for r in json.load(open(DATA)) if series_key(r) in {s["key"] for s in SERIES}})
    updated = f"InferenceX data: {dates[0]} .. {dates[-1]} (fetched 2026-12-02)      Source: SemiAnalysis InferenceX\u2122"
    note = ("ATOMesh points: MiniMax-M3.1-Flash NVFP4 KV, DSpark k=7 at a forced acceptance of 4.04 (InferenceX rows use MTP with real acceptance),\n"
            "AgentX trace c240 for one hour, Mooncake Store CPU tier; one point per run. Throughput = total tok/s over all 12 chips.")
    common = dict(series=SERIES, updated=updated, note=note,
                  footer="inferencex.semianalysis.com/infx/inference/minimax-m31-flash")
    layouts = {
        "itl": {"tags": {}, "star": [((14, 16), "left"), ((14, -16), "left")]},
        "e2e": {"tags": {"gb300_dynamo-vllm": (205, 40500), "b300_sglang": (173, 28961),
                         "mi355x_vllm": (176, 63524), "mi355x_vllm-disagg": (104.2, 37477)},
                "star": [((90, 70), "left"), ((120, 22), "left")]},
    }
    for x_metric, key, title, xlabel, xmax, xstep, out in [
        ("p90_intvty", "itl", "MiniMax-M3.1-Flash Agentic Token Throughput per Chip vs. P90 Interactivity",
         "P90 Interactivity (tok/s/user)", 900, 100, "InferenceX_MiniMax-M3.1_interactivity_pareto.png"),
        ("p90_e2e_norm_intvty", "e2e", "MiniMax-M3.1-Flash Agentic Token Throughput per Chip vs. P90 E2E Normalized Interactivity",
         "P90 E2E Normalized Interactivity (tok/s/user)", 480, 40, "InferenceX_MiniMax-M3.1_e2e_pareto.png"),
    ]:
        rows = load_rows(x_metric)
        dump(rows, x_metric)
        lay = layouts[key]
        stars = [{**s, "x": s[key], "label_offset": lay["star"][i][0], "ha": lay["star"][i][1], "arrow": key == "e2e"}
                 for i, s in enumerate(STARS)]
        draw_chart(rows, title=title, x_label=xlabel, x_max=xmax, x_step=xstep, y_max=200000, y_step=20000,
                   out_path=ROOT / out, tag_anchors=lay["tags"], stars=stars, **common)


if __name__ == "__main__":
    main()
