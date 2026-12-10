"""Charts for the webpage.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

# Reference categorical palette, fixed order (dataviz skill): blue, orange, aqua.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT_GRAY = "#9c9c9c", "#d9d9d9"
TEXT, TEXT_2 = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": TEXT_2, "axes.edgecolor": LIGHT_GRAY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#eeeeee", "grid.linewidth": 0.8, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "text.color": TEXT, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
    "svg.hashsalt": "hw4", "pdf.fonttype": 42,
})

# Approaches on the budget chart: (results key, label, color, line style, width).
_LINES = [
    ("gradient_boosting", "Gradient-boosted trees", BLUE, "-", 2.2),
    ("logistic_regression", "Logistic regression", AQUA, "-", 2.0),
    ("points_rule", "Points rule (non-AI)", ORANGE, "-", 2.0),
    ("lowest_income", "Lowest income first", GRAY, "-", 1.6),
    ("random", "Random", GRAY, "--", 1.4),
]


def recall_by_budget(approaches: dict, path: Path) -> None:
    """Draw share of uninsured reached vs. share contacted.

    Args:
        approaches (dict): Results per approach key; each needs a
            ``by_budget`` dict mapping budget (as text) to metrics.
        path (pathlib.Path): Output image file.

    Returns:
        None. Saves the line chart to ``path``.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ends = []
    for key, label, color, style, width in _LINES:
        by = approaches[key]["by_budget"]
        x = [float(b) * 100 for b in by]
        y = [m["recall"] * 100 for m in by.values()]
        ax.plot(x, y, style, color=color, linewidth=width, marker="o", markersize=4)
        ends.append([y[-1], label, color])
    # Direct labels at the right end, nudged apart so they never overlap.
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 3.6)
    for y, label, color in ends:
        ax.annotate(label, (50.8, y), va="center", fontsize=9.5, color=TEXT,
                    annotation_clip=False)
    ax.axvline(20, color=LIGHT_GRAY, linewidth=1, zorder=0)
    ax.text(20.6, 3, "20% budget used\nin the main results", fontsize=8.5, color=TEXT_2)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 100)
    ax.set_xlabel("People contacted (% of Texans under 65, highest score first)")
    ax.set_ylabel("Uninsured people reached (%)")
    ax.set_title("Share of uninsured people reached at each outreach budget (test set)")
    fig.savefig(path)
    plt.close(fig)


def recall_by_group(failures: dict, path: Path) -> None:
    """Draw each group's recall at the 20% budget, trees vs. rule.

    Args:
        failures (dict): Output of ``failures.breakdown``; the age,
            income and citizenship sections are drawn.
        path (pathlib.Path): Output image file.

    Returns:
        None. Saves the horizontal bar chart to ``path``.
    """
    sections = ["Age", "Income vs. poverty line", "Citizenship"]
    rows = [(sec, r) for sec in sections for r in failures[sec]]
    labels = [f"{r['group']}" for _, r in rows]
    trees = np.array([r["recall_gradient_boosting"] for _, r in rows]) * 100
    rule = np.array([r["recall_points_rule"] for _, r in rows]) * 100
    y = np.arange(len(rows))[::-1].astype(float)
    # Extra gap between sections.
    for i, (sec, _) in enumerate(rows):
        y[i] -= sections.index(sec) * 0.8
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    h = 0.38
    ax.barh(y + h / 2, trees, height=h - 0.04, color=BLUE, label="Gradient-boosted trees")
    ax.barh(y - h / 2, rule, height=h - 0.04, color=ORANGE, label="Points rule (non-AI)")
    for yi, t, r in zip(y, trees, rule):
        ax.text(t + 1, yi + h / 2, f"{t:.0f}%", va="center", fontsize=8.5, color=TEXT)
        ax.text(r + 1, yi - h / 2, f"{r:.0f}%", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, labels)
    for sec in sections:
        top = max(yi for yi, (s_, _) in zip(y, rows) if s_ == sec)
        ax.text(-1, top + 0.62, sec, fontsize=9.5, fontweight="bold", ha="right")
    ax.set_xlim(0, 105)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlabel("Uninsured people in the group who are reached (%), contacting the top 20%")
    ax.set_title("Share of each group's uninsured people reached (test set)")
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(path)
    plt.close(fig)

# Plain-English questions for "<flag> <= 0.5" splits (left branch = yes).
_FLAG_QUESTIONS = {
    "not_citizen": "U.S. citizen?",
    "self_employed": "Not self-employed?",
    "unemployed": "Not unemployed?",
    "not_in_labor_force": "In the labor force?",
    "private_employee": "Not a private-sector employee?",
    "government_worker": "Not a government worker?",
    "has_disability": "No disability?",
    "married": "Not married?",
}
# Plain-English wording for "<amount> <= threshold" splits.
_AMOUNT_QUESTIONS = {
    "income_pct_of_poverty": lambda t: f"Income at most {t:.0f}% of poverty line?",
    "age": lambda t: f"Age {t:.0f} or under?",
    "education_level": lambda t: ("At most some college (under 1 year)?" if t == 18
                                  else f"Education code at most {t:.0f}?"),
    "hours_per_week": lambda t: f"Works at most {t:.0f} hours a week?",
    "personal_income": lambda t: f"Personal income at most ${t:,.0f}?",
}


def _question(split_text: str) -> str:
    """Turn a "feature <= threshold" split into a yes/no question.

    Args:
        split_text (str): Split text from ``plot_tree``, such as
            "age <= 18.5".

    Returns:
        str: Plain-English question. Thresholds of known amounts are
            cut to whole numbers.
    """
    name, threshold = re.match(r"(\w+) <= ([-\d.]+)", split_text).groups()
    t = float(threshold)
    if t == 0.5 and name in _FLAG_QUESTIONS:
        return _FLAG_QUESTIONS[name]
    if name in _AMOUNT_QUESTIONS:
        return _AMOUNT_QUESTIONS[name](int(t))
    return f"{name} at most {t:g}?"


def distilled_tree(tree, feature_names: list, path: Path) -> None:
    """Draw the small tree with plain-English questions and percentages.

    Args:
        tree (sklearn.tree.DecisionTreeRegressor): Fitted distilled
            tree.
        feature_names (list[str]): Input column names, in fit order.
        path (pathlib.Path): Output image file.

    Returns:
        None. Saves the tree diagram to ``path``.
    """
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(tree, feature_names=feature_names, filled=True, rounded=True,
              impurity=False, proportion=True, precision=3, ax=ax, fontsize=10)
    for t in ax.texts:
        lines = t.get_text().split("\n")
        out = []
        for line in lines:
            if "<=" in line:
                out.append(_question(line))
            elif line.startswith("samples = "):
                out.append(f"{float(line.split('= ')[1].rstrip('%')):.0f}% of sample")
            elif line.startswith("value = "):
                out.append(f"predicted: {float(line.split('= ')[1]):.0%}")
        if out:
            t.set_text("\n".join(out))
        elif t.get_text().strip() in ("True", "False"):
            t.set_text("Yes" if t.get_text().strip() == "True" else "No")
    ax.set_title("Distilled decision tree: three yes/no questions that approximate the "
                 "trees model\n(left branch = yes; each box: share of the training sample, and "
                 "the trees model's average predicted chance of being uninsured)", fontsize=12)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
