"""Run the full analysis and build the webpage in docs/.

Outputs:
    docs/results.json    every number used on the page
    docs/figures/*.png   charts
    docs/index.html      the webpage (served by GitHub Pages)
"""

import html
import json
import sys
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import charts  # noqa: E402
from src.experiment import run  # noqa: E402
from src.uncertainty import N_ROUNDS  # noqa: E402

DOCS = ROOT / "docs"
FIGURES = DOCS / "figures"
REPO_URL = "https://github.com/rh0123/15561-hw4-uninsured-texas"
GB_TREES = 300  # max_iter of the trees model in src/models.py

LABELS = {
    "treat_no_one": "Treat no one",
    "random": "Random",
    "lowest_income": "Lowest income first",
    "points_rule": "Points rule (non-AI)",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient-boosted trees",
}


def pct(x, digits=1) -> str:
    """Format a fraction as a percent, e.g. 0.547 -> "54.7%".

    Args:
        x (float | None): Fraction; None or NaN gives "n/a".
        digits (int): Decimal places.

    Returns:
        str: Percent text, with a Unicode minus sign for negatives.
    """
    if x is None or x != x:
        return "n/a"
    return f"{x * 100:.{digits}f}%".replace("-", "−")


def pts(x) -> str:
    """Format a fraction difference as percentage points.

    Args:
        x (float): Difference, e.g. 0.087 -> "8.7 points".

    Returns:
        str: Percentage-point text with one decimal.
    """
    return f"{x * 100:.1f} points"


def ci(b: dict, digits=1) -> str:
    """Format a bootstrap range as "low–high%".

    Args:
        b (dict): ``low`` and ``high`` fractions from
            ``uncertainty.bootstrap``.
        digits (int): Decimal places.

    Returns:
        str: Range text, e.g. "41.2–45.0%".
    """
    return f"{b['low'] * 100:.{digits}f}–{b['high'] * 100:.{digits}f}%"


def _clean(obj):
    """Round floats so the JSON is readable and identical across runs.

    Args:
        obj (Any): Value to clean; dicts and lists are walked.

    Returns:
        Any: Same structure with floats rounded to 6 decimals.
    """
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def main_table(r) -> str:
    """Build the HTML rows of the main results table.

    Args:
        r (dict): Results from ``experiment.run``.

    Returns:
        str: One row per approach; the points rule and both models
            include bootstrap ranges.
    """
    A, B = r["approaches"], r["bootstrap"]
    rows = []
    for key, label in LABELS.items():
        m, a = A[key]["main"], A[key]
        prec, rec = pct(m["precision"]), pct(m["recall"])
        if f"{key}|precision" in B and key not in ("random", "lowest_income"):
            prec += f" <span class='note'>[{ci(B[key + '|precision'])}]</span>"
            rec += f" <span class='note'>[{ci(B[key + '|recall'])}]</span>"
        pr_auc = f"{a['pr_auc']:.2f}" if "pr_auc" in a else "n/a"
        cls = " class='ml'" if key in ("logistic_regression", "gradient_boosting") else ""
        mcc = f"{m['mcc']:.2f}".replace("-", "−")
        rows.append(f"<tr{cls}><th scope='row'>{label}</th><td>{prec}</td><td>{rec}</td>"
                    f"<td>{pct(m['balanced_accuracy'])}</td><td>{mcc}</td>"
                    f"<td>{pr_auc}</td><td>{pct(m['accuracy'])}</td></tr>")
    return "\n".join(rows)


def budget_table(r) -> tuple[str, str]:
    """Build the header cells and HTML rows for recall at each budget.

    Args:
        r (dict): Results from ``experiment.run``.

    Returns:
        tuple[str, str]: Header cells and body rows.
    """
    A = r["approaches"]
    budgets = list(A["gradient_boosting"]["by_budget"])
    head = "".join(f"<th>Contact {float(b) * 100:.0f}%</th>" for b in budgets)
    rows = []
    for key in ("gradient_boosting", "logistic_regression", "points_rule", "lowest_income", "random"):
        cells = "".join(f"<td>{pct(A[key]['by_budget'][b]['recall'], 0)}</td>" for b in budgets)
        rows.append(f"<tr><th scope='row'>{LABELS[key]}</th>{cells}</tr>")
    return head, "\n".join(rows)


def failure_table(r) -> str:
    """Build the HTML rows of the by-group breakdown (test set).

    Args:
        r (dict): Results from ``experiment.run``.

    Returns:
        str: A heading row per section, then one row per group.
    """
    rows = []
    for sec in ("Age", "Income vs. poverty line", "Citizenship", "Hispanic origin", "Race"):
        rows.append(f"<tr><th scope='row' colspan='6'><strong>{sec}</strong></th></tr>")
        for g in r["failures"][sec]:
            rows.append(
                f"<tr><th scope='row'>{html.escape(g['group'])}</th><td>{pct(g['uninsured_rate'], 0)}</td>"
                f"<td>{pct(g['share_of_all_uninsured'], 0)}</td><td>{pct(g['recall_points_rule'], 0)}</td>"
                f"<td>{pct(g['recall_gradient_boosting'], 0)}</td>"
                f"<td>{pct(g['missed_share_gradient_boosting'], 0)}</td></tr>")
    return "\n".join(rows)


def race_table(r) -> str:
    """Build HTML rows comparing the trees model with and without race.

    Covers race and Hispanic origin, from training CV.

    Args:
        r (dict): Results from ``experiment.run``.

    Returns:
        str: Rows for overall recall, PR-AUC and recall per group,
            skipping "Other or multiple".
    """
    w, wo = r["race_comparison"]["base"], r["race_comparison"]["base_no_race_ethnicity"]
    rows = [("Recall, everyone", w["overall"]["recall"], wo["overall"]["recall"]),
            ("PR-AUC", None, None)]
    out = []
    for label, a, b in rows:
        if label == "PR-AUC":
            out.append(f"<tr><th scope='row'>{label}</th><td>{w['pr_auc']:.3f}</td><td>{wo['pr_auc']:.3f}</td></tr>")
        else:
            out.append(f"<tr><th scope='row'>{label}</th><td>{pct(a)}</td><td>{pct(b)}</td></tr>")
    for sec in ("Hispanic origin", "Race"):
        for g in w["groups"][sec]:
            if g == "Other or multiple":
                continue
            out.append(f"<tr><th scope='row'>Recall, {g}</th><td>{pct(w['groups'][sec][g])}</td>"
                       f"<td>{pct(wo['groups'][sec][g])}</td></tr>")
    return "\n".join(out)


def error_table(r) -> str:
    """Build the HTML rows of the error-handling demo.

    Args:
        r (dict): Results from ``experiment.run``.

    Returns:
        str: One row per demo case.
    """
    rows = []
    for c in r["error_handling"]["cases"]:
        score = "blank" if c["score"] is None else f"{c['score']:.2f}"
        msg = c["message"] or "—"
        rows.append(f"<tr><th scope='row'>{html.escape(c['case'])}</th><td>{c['status']}</td>"
                    f"<td>{score}</td><td style='white-space:normal;text-align:left'>"
                    f"{html.escape(msg)}</td></tr>")
    return "\n".join(rows)


def _best_cv(sel_entry: dict, feature_set: str) -> dict:
    """Return the CV row for the chosen settings of one input set.

    Args:
        sel_entry (dict): One model's entry from
            ``select_on_training``.
        feature_set (str): Input set, a key in its ``by_set``.

    Returns:
        dict: The CV log row whose ``params`` match the chosen ones.
    """
    res = sel_entry["by_set"][feature_set]
    return next(x for x in res["cv"] if x["params"] == res["chosen"])


def context(r) -> dict:
    """Collect every placeholder value for the page template.

    Args:
        r (dict): Results from ``experiment.run``.

    Returns:
        dict: Placeholder name mapped to its value, mostly formatted
            text.
    """
    A, B, c, s = r["approaches"], r["bootstrap"], r["counts"], r["split"]
    gb, lr, rule = A["gradient_boosting"], A["logistic_regression"], A["points_rule"]
    sel = r["selection"]
    gb_cv = [x["pr_auc"] for x in sel["gradient_boosting"]["by_set"]["base_no_race_ethnicity"]["cv"]]
    fails = {g["group"]: g for sec in r["failures"].values() for g in sec}
    dist = r["distilled_tree"]
    head, btable = budget_table(r)
    fmt_params = lambda p: ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in p.items())  # noqa: E731
    return {
        "repo_url": REPO_URL,
        "n_all": f"{c['all_people']:,}", "n_civ": f"{c['civilian_noninstitutional']:,}",
        "n_u65": f"{c['under_65']:,}", "n_filled": f"{c['filled_in_dropped']:,}",
        "n_final": f"{c['final']:,}", "check_rate": pct(c["check_uninsured_rate_all_ages"], 2),
        "n_train": f"{s['train_people']:,}", "n_test": f"{s['test_people']:,}",
        "n_test_hh": f"{s['test_households']:,}", "test_rate": pct(s["test_uninsured_weighted"]),
        "gb_recall": pct(gb["main"]["recall"]), "rule_recall": pct(rule["main"]["recall"]),
        "random_recall": pct(A["random"]["main"]["recall"]),
        "gap_gb_rule": pts(gb["main"]["recall"] - rule["main"]["recall"]),
        "gap_gb_rule_ci": ci(B["gap|gradient_boosting-points_rule|recall"]).replace("%", " points"),
        "gap_gb_lr": f"{(gb['main']['recall'] - lr['main']['recall']) * 100:.1f}",
        "gap_gb_lr_ci": ci(B["gap|gradient_boosting-logistic_regression|recall"]).replace("%", " points"),
        "lr_params": fmt_params(sel["logistic_regression"]["params"]),
        "gb_params": fmt_params(sel["gradient_boosting"]["params"]),
        "gb_cv_range": f"PR-AUC {min(gb_cv):.3f} to {max(gb_cv):.3f}",
        "tno_accuracy": pct(A["treat_no_one"]["main"]["accuracy"]),
        "n_boot": N_ROUNDS,
        "main_table": main_table(r), "budget_head": head, "budget_table": btable,
        "gb_tp": pct(gb["main"]["tp"]), "gb_fn": pct(gb["main"]["fn"]),
        "gb_fp": pct(gb["main"]["fp"]), "gb_tn": pct(gb["main"]["tn"]),
        "rule_tp": pct(rule["main"]["tp"]), "rule_fn": pct(rule["main"]["fn"]),
        "rule_fp": pct(rule["main"]["fp"]), "rule_tn": pct(rule["main"]["tn"]),
        "gb50_flagged": pct(gb["cutoff_50"]["flagged_share"]),
        "gb50_precision": pct(gb["cutoff_50"]["precision"]), "gb50_recall": pct(gb["cutoff_50"]["recall"]),
        "gb50_accuracy": pct(gb["cutoff_50"]["accuracy"]),
        "gb_brier": f"{gb['brier']:.3f}", "tno_brier": f"{A['treat_no_one']['brier']:.3f}",
        "brier_gain": pct(1 - gb["brier"] / A["treat_no_one"]["brier"], 0),
        "gb_miss": pct(1 - gb["main"]["recall"]),
        "failure_table": failure_table(r),
        "rc_citizen": pct(fails["Citizen"]["recall_gradient_boosting"]),
        "rc_citizen_ci": ci(B["group|Citizens|recall"]),
        "citizen_share": pct(fails["Citizen"]["share_of_all_uninsured"], 0),
        "rc_child": pct(fails["0-18"]["recall_gradient_boosting"]),
        "rc_child_ci": ci(B["group|Children 0-18|recall"]),
        "rc_mid": pct(fails["200-399%"]["recall_gradient_boosting"]),
        "rc_mid_ci": ci(B["group|Income 200-399% of poverty|recall"]),
        "gb_trees": GB_TREES,
        "tree_recall": pct(dist["test"]["main"]["recall"]),
        "tree_cv_sizes": "; ".join(f"depth {x['depth']} {pct(x['recall'])}"
                                   for x in dist["cv_by_size"] if x["kind"] == "distilled"),
        "hh_gain_gb": f"{sel['gradient_boosting']['household_gain']:+.3f}",
        "hh_gain_lr": f"{sel['logistic_regression']['household_gain']:+.3f}",
        "hisp_rate": pct(fails["Hispanic"]["uninsured_rate"], 0),
        "nonhisp_rate": pct(fails["Not Hispanic"]["uninsured_rate"], 0),
        "race_table": race_table(r),
        "error_table": error_table(r),
        "n_test_rows_ok": f"{r['error_handling']['test_rows_ok']:,}",
        "gb_cv_recall": pct(_best_cv(sel["gradient_boosting"], "base_no_race_ethnicity")["recall"]),
        "py_libs": "pandas, scikit-learn, matplotlib",
    }


def main() -> None:
    """Run everything, then write results, charts and the webpage.

    Args:
        None.

    Returns:
        None. Writes ``docs/results.json``, ``docs/figures/*.png`` and
        ``docs/index.html``.
    """
    results, tree = run(return_tree=True)
    results = _clean(results)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (DOCS / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    charts.distilled_tree(tree, list(tree.feature_names_in_), FIGURES / "distilled_tree.png")
    charts.recall_by_budget(results["approaches"], FIGURES / "recall_by_budget.png")
    charts.recall_by_group(results["failures"], FIGURES / "recall_by_group.png")
    page = Template((ROOT / "site" / "template.html").read_text()).substitute(context(results))
    (DOCS / "index.html").write_text(page)
    print("Wrote docs/results.json, docs/figures/*.png and docs/index.html")


if __name__ == "__main__":
    main()
