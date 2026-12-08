"""Render Figs. 3–6 of the TDSC submission from the GitHub training archive."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_paper_figures import load_results

METHODS = ("FedAvg", "DPFedAvg", "HEFedAvg", "LDP-FL", "AdapLDP-FL",
           "SCAFFOLD", "FedMut", "FedPVR", "Adap-CTA")
COLORS = ("#0072B2", "#56B4E9", "#BE8D00", "#777777", "#7057A3",
          "#CC79A7", "#009E73", "#9B7119", "#D55E00")
LINES = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)), "-", "--", "-.", "-")
DISTRIBUTIONS = ("d=0.2", "d=0.5", "d=0.8", "IID")
LABELS = (r"$d=0.2$", r"$d=0.5$", r"$d=0.8$", "IID")
GROUPS = (("Cifar10", "resnet", "CIFAR-10 / ResNet-18", .8),
          ("Cifar100", "VGG11", "CIFAR-100 / VGG variant", .5),
          ("Cifar10", "VGG11", "CIFAR-10 / VGG variant", .9),
          ("Cifar100", "resnet", "CIFAR-100 / ResNet-18", .4))


def plot_curves(ax, results, group):
    for i, method in enumerate(METHODS):
        series = results[(*group, method)]
        primary = method == "Adap-CTA"
        line, = ax.plot(series["x"], series["accuracy"], label=method, color=COLORS[i],
                        linestyle=LINES[i], linewidth=1.05 if primary else .6,
                        marker="D" if primary else None, markevery=100, markersize=1.9,
                        zorder=4 if primary else 2)
        np.testing.assert_array_equal(line.get_xdata(), np.arange(1, 801))
        np.testing.assert_array_equal(line.get_ydata(), series["accuracy"])
    ax.grid(axis="y", color="#dfe3e8", linewidth=.45, linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=.5, labelsize=6.5, pad=1.5)


def image_figure(results):
    fig = plt.figure(figsize=(7.16, 5.65))
    sections = fig.add_gridspec(2, 2, left=.065, right=.99, bottom=.08, top=.865,
                                hspace=.40, wspace=.24)
    for index, (dataset, model, heading, upper) in enumerate(GROUPS):
        section = sections[index // 2, index % 2]
        subplots = section.subgridspec(2, 2, hspace=.34, wspace=.17)
        bounds = section.get_position(fig)
        fig.text((bounds.x0 + bounds.x1) / 2, bounds.y1 + .015,
                 f"({chr(97 + index)}) {heading}", ha="center", va="bottom",
                 fontsize=8, fontweight="bold")
        for k, (dist, label) in enumerate(zip(DISTRIBUTIONS, LABELS)):
            ax = fig.add_subplot(subplots[k // 2, k % 2])
            plot_curves(ax, results, (dataset, model, dist))
            ax.set(xlim=(0, 800), ylim=(0, upper), xticks=[0, 400, 800])
            ax.set_yticks(np.arange(0, upper + .01, .2 if dataset == "Cifar10" else .1))
            ax.text(.04, .94, label, transform=ax.transAxes, va="top", fontsize=6.5, zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.6))
            if k >= 2:
                ax.set_xlabel("Training round", labelpad=2)
            if k % 2 == 0:
                ax.set_ylabel("Global accuracy", labelpad=2)
            ax.tick_params(labelbottom=k >= 2, labelleft=k % 2 == 0)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
               frameon=False, fontsize=7.5, columnspacing=1.2, handlelength=2.)
    assert len(fig.axes) == 16 and all(len(ax.lines) == 9 for ax in fig.axes)
    return fig


def language_figure(results):
    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    plot_curves(ax, results, ("Shakespeare", "Transformer", "d=0.2"))
    ax.set(xlim=(0, 800), ylim=(0, .5), xticks=[0, 200, 400, 600, 800],
           xlabel="Training round", ylabel="Global accuracy")
    ax.set_title(r"Transformer, $d=0.2$", fontsize=8, pad=4)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=6.5, columnspacing=.9, handlelength=1.9)
    fig.subplots_adjust(left=.14, right=.98, bottom=.18, top=.70)
    return fig


def cumulative_costs(results, distribution):
    components = []
    for method in METHODS:
        series = results[("Cifar10", "resnet", distribution, method)]
        assert np.isclose(series["target"], .60) and series["costs"].shape == (800, 3)
        components.append(series["costs"].sum(axis=0) / 1000)
    return np.array(components)


def cost_figure(results):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.0))
    for index, (ax, dist) in enumerate(zip(axes.flat, DISTRIBUTIONS)):
        values = cumulative_costs(results, dist)
        left = np.zeros(len(METHODS))
        for heights, name, color in zip(values.T, ("Energy", "Privacy", "Accuracy loss"),
                                        ("#4B78A8", "#E9C46A", "#D67967")):
            ax.barh(METHODS, heights, left=left, label=name, height=.65, color=color,
                    edgecolor="white", linewidth=.3)
            left += heights
        ax.invert_yaxis()
        ax.set(xlim=(0, 18), xticks=[0, 5, 10, 15], xlabel=r"Total cost ($\times 10^3$)")
        ax.set_title(f"({chr(97 + index)}) {LABELS[index]}", fontsize=8)
        ax.grid(axis="x", color="#d8dde3", linestyle="--", linewidth=.4)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, width=.5, labelsize=6.5)
        ax.get_yticklabels()[-1].set(color="#B94F00", fontweight="bold")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=8)
    fig.subplots_adjust(left=.13, right=.99, top=.86, bottom=.11, wspace=.40, hspace=.64)
    return fig


def pareto_figure(results):
    cost = cumulative_costs(results, "d=0.2").sum(axis=1)
    accuracy = np.array([100 * results[("Cifar10", "resnet", "d=0.2", m)]["accuracy"][-1]
                         for m in METHODS])
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    handles = []
    for i, marker in enumerate(("o", "s", "^", "v", "P", "s", "X", "^", "D")):
        ax.scatter(cost[i], accuracy[i], color=COLORS[i], marker=marker,
                   s=32 if METHODS[i] == "Adap-CTA" else 23, edgecolors="white", linewidths=.4)
        handles.append(Line2D([], [], color=COLORS[i], marker=marker, linestyle="none",
                              markersize=4, label=METHODS[i]))
        dominates = (cost <= cost[i]) & (accuracy >= accuracy[i])
        strict = (cost < cost[i]) | (accuracy > accuracy[i])
        if not np.any(dominates & strict):
            ax.scatter(cost[i], accuracy[i], s=82, facecolors="none", edgecolors="#354052",
                       linewidths=.65)
    for method in ("Adap-CTA", "SCAFFOLD"):
        i = METHODS.index(method)
        ax.annotate(method, xy=(cost[i], accuracy[i]), xytext=(11.1, accuracy[i]),
                    fontsize=7, va="center", color="#283443",
                    arrowprops=dict(arrowstyle="-", color="#7c8795", linewidth=.6))
    ax.set(xlim=(8.5, 16.35), ylim=(35, 71), xticks=[9, 11, 13, 15], yticks=[40, 50, 60, 70],
           xlabel=r"800-round total cost ($\times 10^3$)", ylabel="Final accuracy (%)")
    ax.grid(axis="y", color="#dfe3e8", linestyle="--", linewidth=.45)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=.5, labelsize=7)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               fontsize=6.5, columnspacing=.9, handletextpad=.5)
    fig.subplots_adjust(left=.14, right=.98, bottom=.18, top=.76)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.repo / "results/training/figures/paper"
    data = load_results((args.repo / "results/training").resolve())
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7,
                         "pdf.fonttype": 42, "path.simplify": False})
    output.mkdir(parents=True, exist_ok=True)
    for name, draw in (("Fig03_image_accuracy", image_figure), ("Fig04_cost_800_rounds", cost_figure),
                       ("Fig05_shakespeare_transformer", language_figure),
                       ("Fig06_cost_vs_accuracy", pareto_figure)):
        figure = draw(data)
        figure.savefig(output / f"{name}.pdf")
        plt.close(figure)
