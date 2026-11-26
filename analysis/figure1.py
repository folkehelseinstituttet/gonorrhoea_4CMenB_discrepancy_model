"""Figure 1: the study design, a schematic (no data).

    python analysis/figure1.py

From the top: the model assumptions varied between simulations; the transmission model's two linked
populations; the simulated trial and case-control study, both conducted in each simulation; their VE
estimates and the data each is compared with; the assumptions consistent with both; and, dashed, the
England-like programme simulated with those vaccine models. data.csv holds the boxes' text.
Writes output/figure1/.
"""

import matplotlib.patches as mpatches
import pandas as pd

from common import GROUP_COLOUR, INK, MUTED, plt, save, shade

SCRIPT = "analysis/figure1.py"
TRIAL, OBS = GROUP_COLOUR[1], GROUP_COLOUR[0]
IRR, CC = "#E69F00", "#009E73"  # palette: IRR, TND / case-control
NAME = "figure1"
rows = []  # (box, title, body) for data.csv


def box(ax, x, y, w, h, title, body="", note="", fc="white", ec=MUTED, ls="-", key=None, size=7.2,
        top=True):
    """A rounded box with a bold title, a smaller body and a muted note, centred; (x, y) is the
    lower-left corner. With top=False the title alone is centred vertically."""
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                         fc=fc, ec=ec, lw=0.9, ls=ls))
    cx = x + w / 2
    if not top:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=size, weight="bold", color=INK)
    else:
        ax.text(cx, y + h - 1.3, title, ha="center", va="top", fontsize=size, weight="bold", color=INK)
        yb = y + h - 4.3
        if body:
            ax.text(cx, yb, body, ha="center", va="top", fontsize=size - 1.0, color=INK, linespacing=1.2)
            yb -= 1.6 * (body.count("\n") + 1) + 0.7
        if note:
            ax.text(cx, yb, note, ha="center", va="top", fontsize=size - 1.2, color=MUTED)
    rows.append((key or title, title, " ".join([body.replace("\n", " "), note]).strip()))


def arrow(ax, x0, y0, x1, y1, ls="-", style="-|>"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=INK, lw=0.9, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=9))


def figure():
    fig = plt.figure(figsize=(7.0, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(3, 92)
    ax.axis("off")
    L, R, W = 4, 56, 40  # left and right columns

    # Model assumptions
    box(ax, L, 80, 92, 11, "Model assumptions varied between simulations", fc="#f2f2f2", key="assumptions")
    for cx, head, body in [
            (20, "Sexual networks", "Exposure intensity in each population;\nheterogeneity in sexual activity"),
            (50, "Transmission", "Per-act transmission probability;\nproportion of infections symptomatic"),
            (80, "Vaccine", "Effectiveness; mode of action (leaky or\nall-or-nothing); blunting by prior infection")]:
        ax.text(cx, 86.8, head, ha="center", va="top", fontsize=6.6, weight="bold", color=INK)
        ax.text(cx, 84.6, body, ha="center", va="top", fontsize=6.2, color=INK, linespacing=1.2)
        rows.append(("assumptions", head, body.replace("\n", " ")))
    arrow(ax, 50, 80, 50, 76.5)

    # Transmission model: two linked populations
    box(ax, L, 56.5, 92, 20, "Transmission model: NG and chlamydia in two linked populations",
        key="model")
    box(ax, L + 3, 58.5, W - 6, 12.5, "Trial group", "GBMSM; mainly casual encounters;\nhigh exposure intensity",
        "Calibrated to GoGoVax placebo-arm incidence", fc=shade(TRIAL, 0.25), ec=TRIAL)
    box(ax, R + 3, 58.5, W - 6, 12.5, "Observational group",
        "Adolescents and young adults;\nmainly persistent partnerships", "Calibrated to NG incidence in a US cohort",
        fc=shade(OBS, 0.25), ec=OBS)
    arrow(ax, L + W - 2.6, 64.5, R + 2.6, 64.5, style="<|-|>")
    ax.text(50, 66.2, "About 1% of partnerships\nbetween groups", ha="center", va="bottom", fontsize=6.2, color=MUTED,
            linespacing=1.15)

    # The two studies, both conducted in each simulation
    arrow(ax, L + W / 2, 58.5, L + W / 2, 52)
    arrow(ax, R + W / 2, 58.5, R + W / 2, 52)
    box(ax, L, 41, W, 11, "Simulated randomised trial",
        "Enrolment from the most active tiers, mainly after\na recent NG diagnosis; vaccine or placebo (1:1)",
        "Design as GoGoVax", fc=shade(TRIAL, 0.10), ec=TRIAL)
    box(ax, R, 41, W, 11, "Simulated case-control study",
        "Random sample of the population, 50% vaccinated;\nNG cases and chlamydia controls",
        "Design as most observational studies", fc=shade(OBS, 0.10), ec=OBS)
    ax.text(50, 46.5, "Both studies\nconducted in\neach simulation", ha="center", va="center", fontsize=6.2,
            color=MUTED, linespacing=1.15)

    # VE estimates and the data each is compared with
    arrow(ax, L + W / 2, 41, L + W / 2, 36.5)
    arrow(ax, R + W / 2, 41, R + W / 2, 36.5)
    box(ax, L, 29, W, 7.5, "Trial VE", "1 − incidence rate ratio; compared with GoGoVax", ec=IRR)
    box(ax, R, 29, W, 7.5, "Case-control VE", "1 − odds ratio; compared with observational estimates", ec=CC)

    # Assumptions consistent with both, and the programme
    arrow(ax, L + W / 2, 29, 40, 24.5)
    arrow(ax, R + W / 2, 29, 60, 24.5)
    box(ax, 20, 18, 60, 6.5, "Assumptions consistent with both trial and observational estimates",
        fc="#f2f2f2", top=False)
    arrow(ax, 50, 18, 50, 14, ls=(0, (3, 2)))
    box(ax, 18, 4, 64, 10, "Simulated England-like vaccination programme among GBMSM",
        "Vaccine models consistent with both estimates; impact on NG diagnoses,\n"
        "and VE estimated with the planned evaluation designs", ls=(0, (3, 2)))

    return fig, pd.DataFrame(rows, columns=["box", "title", "body"])


if __name__ == "__main__":
    fig, data = figure()
    save(fig, NAME, data, [], SCRIPT)
