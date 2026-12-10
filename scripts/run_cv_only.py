"""Training-only check: compare input sets and settings with CV.

Never touches the test set. Prints a summary and saves it to
data/cv_only.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.experiment import load_split, select_on_training  # noqa: E402


def main() -> None:
    """Run input-set and setting selection on training households.

    Args:
        None.

    Returns:
        None. Saves the selection to ``data/cv_only.json`` and prints
        a table of CV results.
    """
    train, _test, _counts = load_split()
    selection = select_on_training(train)
    (ROOT / "data" / "cv_only.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f'{"model":20}{"inputs":22}{"settings":40}{"PR-AUC":>14}{"prec@20":>9}{"rec@20":>9}{"MCC":>7}')
    for name, sel in selection.items():
        for fs, res in sel["by_set"].items():
            for r in res["cv"]:
                print(f'{name:20}{fs:22}{str(r["params"]):40}'
                      f'{r["pr_auc"]:8.3f}±{r["pr_auc_sd"]:.3f}'
                      f'{r["precision"]:9.3f}{r["recall"]:9.3f}{r["mcc"]:7.3f}')
        print(f'  -> chosen: {sel["feature_set"]} {sel["params"]}')


if __name__ == "__main__":
    main()
