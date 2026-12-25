from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("D:/SlabLLM/docs/papers/charts")
SLATE = "#0F172A"
COBALT = "#0284C7"
TEAL = "#0D9488"
AMBER = "#B45309"
GRID = "#CBD5E1"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": SLATE,
        "axes.labelcolor": SLATE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": SLATE,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titleweight": "semibold",
    }
)


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def chart1():
    runs = np.arange(1, 6)
    tg = [1.35, 1.35, 1.33, 1.42, 1.31]
    pp = [2.32, 2.35, 2.84, 2.90, 2.28]
    hit = [46.10, 52.31, 52.10, 57.23, 51.86]
    ram = [74.97, 74.95, 74.71, 74.09, 74.87]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6))
    series = [
        (axes[0, 0], tg, "Token generation (tok/s)", COBALT, None),
        (axes[0, 1], pp, "Prompt processing (tok/s)", TEAL, None),
        (axes[1, 0], hit, "Expert hit rate (%)", COBALT, None),
        (axes[1, 1], ram, "Peak sampled RAM (%)", TEAL, 75.0),
    ]
    for ax, values, title, color, cap in series:
        ax.plot(runs, values, marker="o", color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xticks(runs)
        ax.set_xlabel("Run")
        ax.grid(True, color=GRID, linewidth=0.6)
        if cap is not None:
            ax.axhline(cap, color=AMBER, linestyle="--", linewidth=1.2, label="75% cap")
            ax.legend(frameon=False)
            ax.set_ylim(73.5, 75.4)
    fig.suptitle("Chart 1. Qwen3.8 177B five-run mega-test  [MEASURED]", color=SLATE, fontsize=12)
    save(fig, "chart1_qwen38_177b_5run")


def chart2():
    labels = [
        "177B observed\nmin 1,100",
        "177B observed\nmax 1,121",
        "1-handle probe\n1,258",
        "4-handle pooling\n2,630",
    ]
    values = [1100, 1121, 1258, 2630]
    colors = [SLATE, SLATE, COBALT, TEAL]
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    bars = ax.bar(labels, values, color=colors, width=0.68)
    ax.set_ylabel("Raw read throughput (MB/s)")
    ax.set_title("Chart 2. Windows NVMe read throughput  [MEASURED]")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 40, f"{value:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 3100)
    save(fig, "chart2_nvme_4handle")


def chart3():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.2))
    lat_labels = [
        "NVMe write\n0.116 ms",
        "NVMe read\n0.315 ms",
        "USB read\n2.804 ms",
        "USB write avg\n72.97 ms",
        "USB write p95\n88.06 ms",
    ]
    lat = [0.116, 0.315, 2.804, 72.97, 88.06]
    axes[0].bar(lat_labels, lat, color=[TEAL, TEAL, COBALT, AMBER, AMBER])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Completion latency (ms, log scale)")
    axes[0].set_title("Latency cliff")
    axes[0].grid(True, axis="y", color=GRID, linewidth=0.6)

    ram_labels = ["Standby Normal\n16.53 GiB", "Standby Core\n0.073 GiB", "Modified avg\n0.100 GiB"]
    ram = [16.53, 75 / 1024, 102 / 1024]
    axes[1].bar(ram_labels, ram, color=[COBALT, TEAL, AMBER])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("GiB (log scale)")
    axes[1].set_title("Recorded RAM counters")
    axes[1].grid(True, axis="y", color=GRID, linewidth=0.6)
    for idx, value in enumerate(ram):
        axes[1].text(idx, value * 1.15, f"{value:.3f}", ha="center", fontsize=8)
    fig.suptitle("Chart 3. Live multi-bus telemetry  [MEASURED]", color=SLATE, fontsize=12)
    save(fig, "chart3_latency_ram")


def chart4():
    labels = [
        "Measured\nmin 1.31",
        "Measured\nmax 1.42",
        "Modeled\nmin 1.90",
        "Modeled\nmax 2.35",
        "Modeled\nceiling 2.65",
    ]
    values = [1.31, 1.42, 1.90, 2.35, 2.65]
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    bars = ax.bar(labels, values, color=[COBALT, COBALT, TEAL, TEAL, TEAL], width=0.68)
    for bar, modeled in zip(bars, [False, False, True, True, True]):
        if modeled:
            bar.set_hatch("///")
            bar.set_edgecolor(SLATE)
    ax.set_ylabel("Token generation (tok/s)")
    ax.set_title("Chart 4. Latitude 5420 177B envelope  [MEASURED solid / MODELED hatched]")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_ylim(0, 3.1)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.06, f"{value:.2f}", ha="center", fontsize=9)
    save(fig, "chart4_amdahl_envelope")


if __name__ == "__main__":
    chart1()
    chart2()
    chart3()
    chart4()
    print("charts written")
