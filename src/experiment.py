"""Split by household, tune on training data, score on the test set.

Everything before ``score_test`` uses training households only. The
test set is touched once, at the end.
"""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src import baselines, distill, failures, metrics, models, uncertainty
from src.predict import UninsuredScorer, demo_cases
from src.data import load_dataset

SEED = 561
TEST_SHARE = 0.2
MAIN_BUDGET = 0.20
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
MODEL_NAMES = ("logistic_regression", "gradient_boosting")
FINAL_FEATURE_SET = "base_no_race_ethnicity"
DISTILL_DEPTHS = [2, 3, 4, 5, 6]
DISTILL_DEPTH = 3  # chosen for readability (8 groups)


def split_by_household(df):
    """Split 80/20, keeping each household on one side.

    Args:
        df (pandas.DataFrame): People with SERIALNO.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: Train and test rows,
            each with a fresh index.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["SERIALNO"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def load_split():
    """Build the dataset and split it by household.

    Args:
        None.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame, dict]: Train, test,
            and the row counts from ``load_dataset``.
    """
    df, counts = load_dataset()
    train, test = split_by_household(df)
    assert not set(train["SERIALNO"]) & set(test["SERIALNO"]), "household in both sets"
    return train, test, counts


def _best_cv(result: dict) -> dict:
    """Return the CV row for the chosen settings of one input set.

    Args:
        result (dict): ``chosen`` settings and ``cv`` log from
            ``models.tune``.

    Returns:
        dict: The CV log row whose ``params`` match ``chosen``.
    """
    return next(r for r in result["cv"] if r["params"] == result["chosen"])


def select_on_training(train) -> dict:
    """Tune each model on every input set; use the agreed final set.

    Decisions (made after training-only CV checks); every comparison is
    still run and reported:
    - Household inputs added at most about 0.007 PR-AUC and nothing at
      the 20% budget, so they are left out.
    - Race and Hispanic origin are left out: removing them changed
      recall at the 20% budget by under 0.5 points and narrowed recall
      gaps between groups.

    Args:
        train (pandas.DataFrame): Training people.

    Returns:
        dict: Per model, ``feature_set`` (always
            ``FINAL_FEATURE_SET``), its tuned ``params``,
            ``household_gain`` (unweighted PR-AUC with household inputs
            minus without) and ``by_set`` (chosen settings and CV log
            per input set).
    """
    selection = {}
    for name in MODEL_NAMES:
        by_set = {}
        for feature_set in models.FEATURE_SETS:
            best, log = models.tune(name, train, feature_set, MAIN_BUDGET)
            by_set[feature_set] = {"chosen": best, "cv": log}
        base, extra = _best_cv(by_set["base"]), _best_cv(by_set["base_plus_household"])
        gain = extra["pr_auc_unweighted"] - base["pr_auc_unweighted"]
        chosen_set = FINAL_FEATURE_SET
        selection[name] = {"feature_set": chosen_set, "household_gain": gain,
                           "params": by_set[chosen_set]["chosen"], "by_set": by_set}
    return selection


def score_test(train, test, selection) -> tuple[dict, dict]:
    """Fit the chosen models and score every approach on the test set.

    Args:
        train (pandas.DataFrame): Training people.
        test (pandas.DataFrame): Test people.
        selection (dict): Output of ``select_on_training``.

    Returns:
        tuple[dict, dict]: Measures per approach (main budget, ranking
            and by budget; models also get 50% cutoff and Brier score;
            ``treat_no_one`` gets main and Brier only), and the raw
            test-set scores per approach except ``treat_no_one``.
    """
    y, w = test["uninsured"].to_numpy(), test["PWGTP"].to_numpy(dtype=float)
    scores = {
        "random": baselines.random_scores(test, SEED),
        "lowest_income": baselines.lowest_income(test),
        "points_rule": baselines.points_rule(test),
    }
    for name in MODEL_NAMES:
        fs, params = selection[name]["feature_set"], selection[name]["params"]
        scores[name] = models.predict_scores(models.fit(name, params, train, fs), test, fs)

    # Naive probability: everyone gets the training-set uninsured rate.
    train_rate = float(np.average(train["uninsured"], weights=train["PWGTP"]))
    approaches = {"treat_no_one": {
        "main": metrics.treat_no_one_metrics(y, w),
        "brier": metrics.brier_score(y, np.full(len(y), train_rate), w),
    }}
    for name, s in scores.items():
        approaches[name] = {
            "main": metrics.at_budget(y, s, w, MAIN_BUDGET),
            **metrics.ranking_metrics(y, s, w),
            "by_budget": {str(b): metrics.at_budget(y, s, w, b) for b in BUDGETS},
        }
        if name in MODEL_NAMES:  # the ML models output probabilities
            approaches[name]["cutoff_50"] = metrics.at_threshold(y, s, w, 0.5)
            approaches[name]["brier"] = metrics.brier_score(y, s, w)
    return approaches, scores


def _report_groups(test) -> dict:
    """Define the groups whose recall gets a confidence range.

    Args:
        test (pandas.DataFrame): Test people.

    Returns:
        dict[str, numpy.ndarray]: Group label mapped to a boolean mask
            over test rows.
    """
    return {
        "Children 0-18": (test["AGEP"] <= 18).to_numpy(),
        "Citizens": (test["CIT"] != 5).to_numpy(),
        "Not citizens": (test["CIT"] == 5).to_numpy(),
        "Income 200-399% of poverty": test["POVPIP"].between(200, 399).to_numpy(),
        "Hispanic": (test["HISP"] != 1).to_numpy(),
        "Not Hispanic": (test["HISP"] == 1).to_numpy(),
    }


def distill_model(train, test, selection) -> tuple[dict, object]:
    """Distill the trees model into one small tree and test it.

    Compares sizes with training CV, then fits the chosen depth on all
    training data and scores it once on the test set.

    Args:
        train (pandas.DataFrame): Training people.
        test (pandas.DataFrame): Test people.
        selection (dict): Output of ``select_on_training``.

    Returns:
        tuple[dict, DecisionTreeRegressor]: Results (``cv_by_size``,
            ``depth``, ``checklist`` text and ``test`` measures) and
            the fitted tree.
    """
    params = selection["gradient_boosting"]["params"]
    sizes = distill.compare_sizes(train, params, FINAL_FEATURE_SET, DISTILL_DEPTHS, MAIN_BUDGET)
    teacher = distill.teacher_scores(train, params, FINAL_FEATURE_SET)
    tree, checklist = distill.fit_final(train, teacher, "distilled", DISTILL_DEPTH)
    s = distill.tree_scores(tree, distill.readable_inputs(test))
    y, w = test["uninsured"].to_numpy(), test["PWGTP"].to_numpy(dtype=float)
    result = {
        "cv_by_size": sizes, "depth": DISTILL_DEPTH, "checklist": checklist,
        "test": {"main": metrics.at_budget(y, s, w, MAIN_BUDGET),
                 **metrics.ranking_metrics(y, s, w)},
    }
    return result, tree


def race_comparison(train, selection) -> dict:
    """Compare the trees model with vs. without race and ethnicity.

    Training only. Out-of-fold scores, so every person is scored by a
    model that never saw their household.

    Args:
        train (pandas.DataFrame): Training people.
        selection (dict): Output of ``select_on_training``.

    Returns:
        dict: Per input set ("base", "base_no_race_ethnicity"):
            main-budget measures under ``overall``, ``pr_auc``,
            ``roc_auc``, and recall by Hispanic-origin and race group.
    """
    params = selection["gradient_boosting"]["params"]
    y, w = train["uninsured"].to_numpy(), train["PWGTP"].to_numpy(dtype=float)
    out = {}
    for fs in ("base", "base_no_race_ethnicity"):
        s = models.out_of_fold_scores("gradient_boosting", params, train, fs)
        groups = failures.breakdown(train, {"trees": s}, MAIN_BUDGET)
        out[fs] = {
            "overall": metrics.at_budget(y, s, w, MAIN_BUDGET),
            **metrics.ranking_metrics(y, s, w),
            "groups": {sec: {r["group"]: r["recall_trees"] for r in groups[sec]}
                       for sec in ("Hispanic origin", "Race")},
        }
    return out


def error_handling_demo(train, test, selection) -> dict:
    """Run input checks on test rows and on broken copies of one.

    Args:
        train (pandas.DataFrame): Training people.
        test (pandas.DataFrame): Test people.
        selection (dict): Output of ``select_on_training``.

    Returns:
        dict: ``test_rows_ok`` (test rows with status "ok") and
            ``cases`` from ``demo_cases`` for the first test person,
            using a logistic regression scorer.
    """
    scorer = UninsuredScorer("logistic_regression", selection["logistic_regression"]["params"],
                             FINAL_FEATURE_SET).fit(train)
    _, report = scorer.check(test)
    return {"test_rows_ok": int((report["status"] == "ok").sum()),
            "cases": demo_cases(scorer, test.iloc[[0]])}


def run(return_tree: bool = False):
    """Run the full comparison and return every number used on the page.

    Args:
        return_tree (bool): Also return the distilled tree, for drawing.

    Returns:
        dict | tuple[dict, DecisionTreeRegressor]: All results, or
            (results, tree) if ``return_tree`` is True.
    """
    train, test, counts = load_split()
    selection = select_on_training(train)
    approaches, scores = score_test(train, test, selection)
    distilled, tree = distill_model(train, test, selection)
    y, w = test["uninsured"].to_numpy(), test["PWGTP"].to_numpy(dtype=float)
    results = {
        "counts": counts,
        "split": {
            "train_people": len(train), "test_people": len(test),
            "train_households": int(train["SERIALNO"].nunique()),
            "test_households": int(test["SERIALNO"].nunique()),
            "test_uninsured_weighted": float((y * w).sum() / w.sum()),
            "test_uninsured_unweighted": float(y.mean()),
        },
        "main_budget": MAIN_BUDGET,
        "selection": selection,
        "approaches": approaches,
        "failures": failures.breakdown(test, scores, MAIN_BUDGET),
        "bootstrap": uncertainty.bootstrap(test, scores, MAIN_BUDGET, _report_groups(test)),
        "distilled_tree": distilled,
        "race_comparison": race_comparison(train, selection),
        "error_handling": error_handling_demo(train, test, selection),
    }
    return (results, tree) if return_tree else results
