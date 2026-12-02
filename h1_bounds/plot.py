"""Plot instance-level statistics produced by analyze.py. Requires Matplotlib."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    groups = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))["groups"]
    fallback = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": fallback,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for font in ("msyh.ttc", "msyhbd.ttc"):
        path = Path("C:/Windows/Fonts") / font
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    fig, (stages, ratios) = plt.subplots(1, 2, figsize=(10.5, 4.35), layout="constrained")
    colors = {"basic": "#176784", "strong": "#aa520d"}
    labels = {"basic": "工件与机器负荷下界", "strong": "增强下界"}
    keys = ["all", "TA_30x20", "TA_50x20", "DMU_30x20", "DMU_50x20"]
    names = ["合计", "TA 30×20", "TA 50×20", "DMU 30×20", "DMU 50×20"]
    for method, offset in (("basic", -.14), ("strong", .14)):
        data = [groups["all"]["metrics"][f"{method}_{s}_pct"] for s in ("early", "middle", "end")]
        means = np.array([d["mean"] for d in data])
        errors = np.abs(np.array([d["ci95"] for d in data]).T - means)
        xs = np.arange(3) + offset
        stages.bar(xs, means, width=.25, color=colors[method], label=labels[method], zorder=2)
        stages.errorbar(xs, means, yerr=errors, fmt="none", color="#202b30", capsize=3, zorder=3)
        for x, value, upper in zip(xs, means, errors[1]):
            stages.text(x, value + upper + 1.4, f"{value:.1f}", ha="center", fontsize=9)
        data = [groups[key]["metrics"][f"{method}_second_half_high_over_rest"] for key in keys]
        means = np.array([d["mean"] for d in data])
        errors = np.abs(np.array([d["ci95"] for d in data]).T - means)
        ratios.errorbar(means, np.arange(len(keys)) + offset, xerr=errors, marker="o",
                        linestyle="none", color=colors[method], capsize=3)
    stages.set_title("各构造阶段占下界总增量的比例", loc="left", fontweight="bold")
    stages.set_ylabel("实例平均占比（%）")
    stages.set_xticks(range(3), ["前段\n0–40%", "中段\n40–70%", "终局\n70–100%"])
    stages.set_ylim(0, 75)
    stages.grid(axis="y", color="#e1e5e6", zorder=0)
    stages.legend(loc="upper right", frameon=False, fontsize=9)
    ratios.set_title("后半段高拥挤状态的每步下界增量", loc="left", fontweight="bold")
    ratios.set_yticks(range(len(keys)), names)
    ratios.invert_yaxis()
    ratios.set_xlim(left=0)
    ratios.axvline(1., color="#666666", ls="--", lw=1)
    ratios.set_xlabel("高拥挤组 / 其余组（1 表示相等）")
    ratios.grid(axis="x", color="#e1e5e6")
    fig.suptitle("BOPO 贪心轨迹的进度与拥挤诊断", fontsize=15, fontweight="bold")
    fig.savefig(args.results / "diagnostics.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
