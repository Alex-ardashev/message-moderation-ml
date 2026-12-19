"""Static, reproducible dashboards for GitHub and the audit notebook."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter

INK, MUTED, TEAL, ORANGE, BLUE = "#112c3c", "#4f6674", "#037969", "#b74c22", "#435eae"
BG, LINE = "#edf2f4", "#d8e2e7"


def label(fig, x, y, s, size=11, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        s,
        fontsize=size,
        va="center",
        ha=align,
        color=color,
        weight="bold" if bold else "normal",
    )


def box(fig, x, y, w, h, color="white"):
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.013",
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="none",
            zorder=-1,
        )
    )


def page(title, number, cards):
    fig = plt.figure(figsize=(14, 8), facecolor=BG)
    label(fig, 0.045, 0.94, "MODERATION   /   CIVIL COMMENTS", 11, TEAL, True)
    label(
        fig,
        0.955,
        0.94,
        f"OFFLINE REPLAY     •     {number} / 02",
        10,
        MUTED,
        True,
        "right",
    )
    label(fig, 0.043, 0.867, title, 25, INK, True)
    for i, (name, value, detail, color) in enumerate(cards):
        x = 0.04 + i * 0.233
        box(fig, x, 0.606, 0.22, 0.186)
        label(fig, x + 0.018, 0.754, name, 11, MUTED, True)
        label(fig, x + 0.017, 0.696, value, 23, color, True)
        label(fig, x + 0.018, 0.639, detail, 10, MUTED)
    return fig


def finish(fig, name, note):
    label(fig, 0.044, 0.046, note, 10, MUTED)
    path = Path("reports") / (name + ".png")
    fig.savefig(path, dpi=135)
    plt.close(fig)
    return path


def quality(report):
    result = report["comparison"]
    w = result["Weighted"]
    routes = report["routing"]
    fig = page(
        "How well does the classifier detect toxic messages?",
        1,
        [
            ("Weighted F1", f"{w['f1']:.3f}", "Binary classification", TEAL),
            ("Precision", f"{w['precision']:.1%}", "Of all positive predictions", INK),
            ("Recall", f"{w['recall']:.1%}", "Of all toxic messages", INK),
            (
                "Review load",
                f"{routes['review']['volume'] / report['n']:.1%}",
                "Before the extra audit",
                BLUE,
            ),
        ],
    )
    box(fig, 0.04, 0.098, 0.563, 0.476)
    label(fig, 0.06, 0.528, "Weighted F1 by batch", 15, INK, True)
    label(fig, 0.06, 0.481, "2,000 messages per batch   /   Random order", 11, MUTED)
    ax = fig.add_axes([0.092, 0.17, 0.48, 0.26])
    x = [r["batch"] for r in report["timeline"]]
    y = [r["f1"] for r in report["timeline"]]
    ax.axhline(w["f1"], ls="--", color=MUTED, lw=1.3)
    ax.plot(x, y, "o-", color=TEAL, lw=2.7, ms=7)
    ax.set_xticks(x)
    ax.set_ylim(min(y) - 0.04, max(y) + 0.04)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=MUTED)
    ax.grid(axis="y", color=LINE)
    ax.set_axisbelow(True)
    box(fig, 0.617, 0.098, 0.342, 0.476)
    label(fig, 0.638, 0.528, "Effect of sampling on F1", 15, INK, True)
    for j, (k, c) in enumerate(
        zip(("Unweighted", "Weighted", "All labels"), (MUTED, TEAL, BLUE))
    ):
        y = 0.447 - 0.093 * j
        v = result[k]["f1"]
        label(fig, 0.638, y, k, 11, c, True)
        label(fig, 0.935, y, f"{v:.3f}", 12, c, True, "right")
        box(fig, 0.638, y - 0.04, 0.297, 0.016, LINE)
        box(fig, 0.638, y - 0.04, 0.297 * v, 0.016, c)
    lo, hi = report["interval"]
    label(
        fig,
        0.638,
        0.154,
        f"200 audits   /   Middle 95%   {lo:.3f} – {hi:.3f}",
        10,
        MUTED,
    )
    return finish(
        fig,
        "quality",
        f"{report['labels']:,} verdicts from {report['n']:,} messages. The dashed line shows weighted F1 for the full audit. Batch variation includes sampling noise.",
    )


def operations(report):
    r = report["routing"]
    rejected = r["reject"]
    accepted = r["accept"]
    fig = page(
        "Which decisions need a closer look?",
        2,
        [
            (
                "Audited messages",
                f"{report['labels']:,}",
                f"Of {report['n']:,} messages",
                INK,
            ),
            (
                "Rejection precision",
                f"{rejected['toxic_share']:.1%}",
                "Target   ≥ 90%",
                ORANGE if rejected["toxic_share"] < 0.90 else TEAL,
            ),
            (
                "Toxic among accepted",
                f"{accepted['toxic_share']:.2%}",
                f"{accepted['toxic']:,} cases in the sample",
                INK,
            ),
            (
                "Non-toxic rejections",
                f"{rejected['labels'] - rejected['toxic']:,}",
                "In the audited sample",
                ORANGE,
            ),
        ],
    )
    box(fig, 0.04, 0.098, 0.545, 0.476)
    label(fig, 0.06, 0.528, "Sampling by decision", 15, INK, True)
    for x, title in zip(
        (0.06, 0.238, 0.343, 0.438, 0.554),
        ("Route", "Volume", "Sample rate", "Labels", "Toxic labels"),
    ):
        label(fig, x, 0.45, title, 10, MUTED, True, "left" if x == 0.06 else "right")
    for j, (name, row) in enumerate(r.items()):
        y = 0.375 - 0.078 * j
        label(fig, 0.06, y, name.capitalize(), 12, [TEAL, BLUE, ORANGE][j], True)
        for x, t in zip(
            (0.238, 0.343, 0.438, 0.554),
            (
                f"{row['volume']:,}",
                f"{row['probability']:.0%}",
                f"{row['labels']:,}",
                f"{row['toxic']:,}",
            ),
        ):
            label(fig, x, y, t, 12, INK, False, "right")
    label(
        fig, 0.06, 0.145, "Each label represents 1 / sample rate messages.", 10, MUTED
    )
    box(fig, 0.60, 0.098, 0.359, 0.476)
    label(fig, 0.62, 0.528, "Distribution shift", 15, INK, True)
    label(fig, 0.62, 0.45, "PSI", 10, MUTED, True)
    label(fig, 0.818, 0.45, "Replay", 10, MUTED, True, "right")
    label(fig, 0.933, 0.45, "Stress test", 10, MUTED, True, "right")
    for j, key in enumerate(("length", "score")):
        y = 0.375 - j * 0.078
        label(fig, 0.62, y, "Text length" if j == 0 else "Risk score", 12, INK, True)
        for x, group in ((0.818, "baseline"), (0.933, "stress")):
            v = report[group][key]
            label(
                fig, x, y, f"{v:.4f}", 12, ORANGE if v >= 0.2 else TEAL, True, "right"
            )
    label(fig, 0.62, 0.213, "Investigate PSI values of 0.20 or more.", 10, MUTED)
    label(fig, 0.62, 0.158, "Stress sample   /   2,000 long messages", 10, MUTED)
    return finish(
        fig,
        "operations",
        "PSI compares each distribution with the tuning sample. A change in the input mix alone cannot establish a loss of accuracy.",
    )
