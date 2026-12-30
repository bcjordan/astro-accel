"""Regenerate the four paper figures and two compact README charts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from report import GPUS, MAIN, METHODS, NAMES, ROOT, fmt, index, read, survey_times


def rgb(hex_code):
    return tuple(c / 255 for c in bytes.fromhex(hex_code))


INK = rgb("142e41")
MUTED = rgb("446175")
BLUE = rgb("2056a0")
TEAL = rgb("00766e")
RULE = rgb("d7e2e9")
PALE = rgb("f0f5f7")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "font.size": 12,
    }
)


def page(number, title, subtitle, height=8):
    fig = plt.figure(figsize=(14, height), facecolor="white")
    fig.text(0.045, 1 - 0.49 / height, title, weight="bold", size=23)
    fig.text(0.045, 1 - 0.89 / height, subtitle, color=MUTED, size=13)
    fig.text(
        0.955,
        1 - 0.47 / height,
        f"FIGURE   {number:02d}",
        color=TEAL,
        weight="bold",
        ha="right",
        size=12,
    )
    return fig


def save(fig, name, small=False):
    path = ROOT / ("docs" if small else "paper") / "figures" / (name + ".png")
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=160 if small else 210, facecolor="white")
    plt.close(fig)


def table(fig, headers, rows, positions, shade=None, emphasis=None):
    ax = fig.add_axes([0.04, 0.13, 0.92, 0.70])
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) + 0.94, 0)
    ax.axis("off")
    for j, (x, label) in enumerate(zip(positions, headers)):
        ax.text(
            x,
            0.43,
            label,
            ha="center" if j else "left",
            va="center",
            size=11.5,
            weight="bold",
            color=MUTED,
        )
    for i, row in enumerate(rows):
        y = i + 0.94
        ax.add_patch(
            Rectangle((0, y), 1, 0.98, facecolor=PALE if i % 2 == 0 else "white")
        )
        for j, (x, val) in enumerate(zip(positions, row)):
            if shade and (i, j) in shade:
                tint = shade[i, j]
                ax.add_patch(
                    Rectangle((x - 0.061, y + 0.025), 0.122, 0.93, facecolor=tint)
                )
            bold = emphasis and (i, j) in emphasis
            ax.text(
                x,
                y + 0.5,
                val,
                ha="center" if j else "left",
                va="center",
                weight="bold" if bold else "normal",
                size=13,
            )
    ax.axhline(0.93, color=RULE, lw=1.5)


def performance(data):
    fig = page(
        1,
        "Throughput and speedup",
        "Largest batch per workload   /   Median of three warm calls   /   Throughput in units per second",
    )
    rows = []
    shade = {}
    bold = set()
    for i, k in enumerate(MAIN):
        n = max(data[k])
        b = data[k][n]
        row = [NAMES[k], f"{n:,}"] + [fmt(b[m]["per_s"]) for m in METHODS]
        for j, g in enumerate(GPUS, 7):
            speed = b[g]["speedup"]
            row.append(fmt(speed) + "×")
            shade[i, j] = plt.cm.Greys(
                0.055 + 0.23 * np.clip((np.log10(speed) + 1.5) / 4, 0, 1)
            )
            if b[g]["warm_ms"] < min(b[m]["warm_ms"] for m in METHODS[:2]):
                bold.add((i, j))
        rows.append(row)
    table(
        fig,
        [
            "Workload",
            "Units",
            "Ref 1",
            "Ref 4",
            "CPU",
            "L4",
            "L40S",
            "L4 / Ref 1",
            "L40S / Ref 1",
        ],
        rows,
        [0.01, 0.257, 0.346, 0.433, 0.523, 0.611, 0.703, 0.811, 0.937],
        shade,
        bold,
    )
    fig.text(
        0.045,
        0.055,
        "Darker cells indicate higher throughput relative to Ref 1. Bold ratios beat both references. One stack unit is a cube.",
        size=12,
        color=MUTED,
    )
    save(fig, "fig1_throughput_and_speedup")


def scaling(data):
    fig = page(
        2,
        "Batch scaling and device memory",
        "Warm median in milliseconds, logarithmic scale   /   Peak live CuPy pool in MB at the largest batch",
        9.5,
    )
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.077, right=0.975, top=0.79, bottom=0.15, hspace=0.94, wspace=0.29
    )
    for ax, k in zip(axes.flat, [k for k in MAIN if k != "exact"]):
        sizes = sorted(data[k])
        x = np.arange(len(sizes))
        for j, (m, clr, mark) in enumerate(
            [("ref4", MUTED, "^"), ("L4", BLUE, "o"), ("L40S", TEAL, "s")]
        ):
            vals = [data[k][n][m]["warm_ms"] for n in sizes]
            ax.plot(
                x + 0.062 * (j - 1),
                vals,
                marker=mark,
                ms=7,
                lw=2,
                color=clr,
                label="Ref 4" if m == "ref4" else m,
            )
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{n:,}" for n in sizes])
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
        )
        ax.tick_params(which="minor", length=0)
        ax.grid(axis="y", color=RULE)
        ax.set_title(NAMES[k], loc="left", pad=12, weight="bold", fontsize=14)
        ax.margins(x=0.10, y=0.13)
        mem = [data[k][sizes[-1]][g]["pool_mb"] for g in GPUS]
        label = (
            f"Both GPUs   {fmt(mem[0])} MB"
            if mem[0] == mem[1]
            else f"L4   {fmt(mem[0])} MB     L40S   {fmt(mem[1])} MB"
        )
        ax.text(
            0.5,
            -0.30,
            label,
            ha="center",
            transform=ax.transAxes,
            color=MUTED,
            size=11.5,
        )
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.035, 0.89),
        frameon=False,
        ncol=3,
    )
    fig.text(
        0.045,
        0.033,
        "Horizontal positions are batch labels. Symbols are offset for clarity. Memory excludes the device context and compiler.",
        color=MUTED,
        size=12,
    )
    save(fig, "fig2_batch_scaling_and_vram")


def parity(data):
    fig = page(
        3,
        "Where numerical differences matter",
        "Circular BLS preserves the winning bins. The Astropy fast comparison changes thousands of entries.",
        8.5,
    )
    rows = []
    for k in [
        "ls",
        "exact",
        "grid",
        "circular",
        "bls",
        "events",
        "stack",
        "psf",
        "sed",
    ]:
        n = max(data[k])
        r = [data[k][n][g] for g in GPUS]

        def peak(row):
            return max(
                v
                for key, v in row["max_abs"].items()
                if key not in row["index_mismatches"]
            )

        def changes(row):
            return (
                f"{sum(row['index_mismatches'].values()):,}"
                if row["index_mismatches"]
                else "—"
            )

        rows.append(
            [
                NAMES[k],
                f"{n:,}",
                f"{max(map(peak, r)):.2g}",
                changes(r[0]),
                changes(r[1]),
                f"{max(peak(v['vs_cpu']) for v in r):.2g}",
            ]
        )
    table(
        fig,
        [
            "Workload",
            "Units",
            "Max vs Ref 1",
            "Differing index entries\nL4",
            "Differing index entries\nL40S",
            "Max vs CPU",
        ],
        rows,
        [0.012, 0.267, 0.395, 0.56, 0.748, 0.922],
    )
    fig.text(
        0.045,
        0.065,
        "Maxima cover continuous outputs on both GPUs at the stated size. Index counts compare with Ref 1, field by field.",
        color=MUTED,
    )
    fig.text(
        0.045,
        0.032,
        "A dash means there is no index output. The shared grid uses direct native power. See the matrix for NUFFT errors.",
        color=MUTED,
    )
    save(fig, "fig3_numerical_parity_envelope")


def survey():
    fig = page(
        4,
        "Survey time by processing step",
        "End-to-end (read + prepare + compute)   /   Milliseconds   /   Independent linear scale for each survey",
        8.4,
    )
    labels = ["Read", "Prepare", "Compute", "Total"]
    for j, (name, row) in enumerate(read("survey").items()):
        a, b, c, d = survey_times(row)
        y = 0.675 - j * 0.266
        ax = fig.add_axes([0.105, y - 0.055, 0.422, 0.124])
        ax.set_xlim(0, 1.02 * (a + b + max(c, d)))
        ax.set_ylim(-0.5, 1.5)
        ax.set_xticks([])
        ax.set_yticks([1, 0], ["CPU", "L4"])
        for pos, val in enumerate([d, c]):
            left = 0
            for value, color in zip([a, b, val], [rgb("9caec0"), rgb("5c7690"), TEAL]):
                ax.barh(pos, value, left=left, color=color, height=0.52)
                left += value
        title = f"{name}    /    {row['units']:,} " + (
            "stamps"
            if name == "Euclid"
            else f"curves   ·   {row['frequencies']:,} frequencies"
        )
        fig.text(0.045, y + 0.104, title, size=14, weight="bold")
        for x, label, u, v in zip(
            [0.604, 0.713, 0.823, 0.94],
            labels,
            [a, b, c, a + b + c],
            [a, b, d, a + b + d],
        ):
            fig.text(
                x, y + 0.105, label, ha="right", size=11.5, weight="bold", color=MUTED
            )
            for pos, val in zip([0.038, -0.024], [u, v]):
                fig.text(x, y + pos, fmt(val), ha="right", va="center", size=13)
        fig.add_artist(
            plt.Line2D(
                [0.045, 0.95], [y - 0.095] * 2, color=RULE, transform=fig.transFigure
            )
        )
    for x, l, clr in zip(
        [0.045, 0.157, 0.293], labels, [rgb("9caec0"), rgb("5c7690"), TEAL]
    ):
        fig.add_artist(
            Rectangle((x, 0.827), 0.014, 0.02, color=clr, transform=fig.transFigure)
        )
        fig.text(x + 0.022, 0.827, l, size=12)
    fig.text(
        0.045,
        0.022,
        "Totals use one read, one preparation and the median of three warm calls. Scheduling and inter-host transfers are excluded.",
        size=11.5,
        color=MUTED,
    )
    save(fig, "fig4_real_survey_workload_and_architecture")


def compact(data):
    fig, ax = plt.subplots(figsize=(9.4, 5.45))
    fig.subplots_adjust(left=0.324, right=0.951, top=0.775, bottom=0.135)
    fig.text(0.035, 0.90, "GPU speedup over four CPU processes", size=19, weight="bold")
    fig.text(
        0.035,
        0.825,
        "Warm calls at the largest batch size. Values above 1× are faster.",
        size=13,
        color=MUTED,
    )
    ax.set_xscale("log")
    ax.axvline(1, color=MUTED, lw=1.5)
    y = np.arange(len(MAIN))
    for g, off, clr, m in zip(GPUS, [-0.14, 0.14], [BLUE, TEAL], ["o", "s"]):
        ratios = []
        for k in MAIN:
            batch = data[k][max(data[k])]
            ratios.append(batch["ref4"]["warm_ms"] / batch[g]["warm_ms"])
        ax.scatter(ratios, y + off, color=clr, s=64, label=g, marker=m, zorder=4)
    ax.set_yticks(y, [NAMES[k] for k in MAIN], fontsize=13)
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01×", "0.1×", "1×", "10×", "100×"])
    ax.tick_params(which="minor", length=0)
    ax.grid(axis="x", color=RULE)
    fig.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.988),
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.05,
        frameon=False,
        fontsize=12,
    )
    save(fig, "readme_speedup", True)
    fig = plt.figure(figsize=(9.4, 3.65))
    fig.text(
        0.035,
        0.86,
        "Direct CUDA and nifty-ls on two sampling grids",
        size=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.735,
        "1,000 curves   /   Warm median in milliseconds   /   Lower is faster",
        color=MUTED,
        size=13,
    )
    for x, text in zip(
        [0.038, 0.575, 0.74, 0.95], ["Sampling", "Device", "native", "nifty-ls"]
    ):
        fig.text(
            x, 0.60, text, ha="left" if x < 0.1 else "right", weight="bold", size=13
        )
    for i, k in enumerate(["grid", "short"]):
        b = data[k][1000]
        for j, g in enumerate(GPUS):
            y = 0.465 - 0.116 * j - 0.277 * i
            if j == 0:
                fig.text(
                    0.038,
                    y,
                    "Shared · 4,096 frequencies"
                    if i == 0
                    else "Ragged · 16 frequencies",
                    size=13,
                )
            fig.text(0.575, y, g, ha="right", size=13)
            times = [b[m]["warm_ms"] for m in [g, "cuFINUFFT " + g]]
            for x, v in zip([0.74, 0.95], times):
                fig.text(
                    x,
                    y,
                    fmt(v),
                    ha="right",
                    size=14,
                    color=TEAL if v == min(times) else INK,
                    weight="bold" if v == min(times) else "normal",
                )
    fig.add_artist(
        plt.Line2D(
            [0.036, 0.954], [0.275, 0.275], color=RULE, transform=fig.transFigure
        )
    )
    save(fig, "readme_grids", True)


if __name__ == "__main__":
    matrix = index()
    performance(matrix)
    scaling(matrix)
    parity(matrix)
    survey()
    compact(matrix)
