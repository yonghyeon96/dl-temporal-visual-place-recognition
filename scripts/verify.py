"""Check saved results and notebook syntax with the Python standard library."""
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(phase, name):
    with (ROOT / "results" / f"phase{phase}" / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def check():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 6
    for path in notebooks:
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")

    core = {(r["model"], r["route"], r["method"], r["L"]): r
            for r in rows(2, "all_metrics") if r["panel"] == "core"}
    first = rows(1, "metrics")
    assert len(first) == 156
    for row in first:
        other = core[row["model"], row["query"], row["method"], row["L"]]
        for metric in ("R1", "R5", "R10", "MAE"):
            field = metric if metric == "MAE" else metric + "_t" + row["tol"]
            assert isclose(float(row[metric]), float(other[field]))
    assert len(rows(3, "summary")) == 54
    assert len(rows(4, "selected_epochs")) == 90
    scores = {(r["model"], r["panel"], r["L"]): float(r["R1"])
              for r in rows(5, "summary") if r["method"] == "multi" and r["mode"] == "raw"}
    for r in rows(4, "summary"):
        if r["model"] in ("DINOv2", "DINOv2_B"):
            assert isclose(scores[r["model"], "anchor", "5"], float(r["multi"]))
    audit = rows(6, "phase5_check")
    assert len(audit) == 75 and max(abs(float(r["diff_pp"])) for r in audit) < 1e-6
    for variant in ("primary", "strict", "loose"):
        groups = [r for r in rows(6, "condition_" + variant)
                  if r["model"] == "SALAD322" and r["L"] == "31"]
        assert sum(int(r["n"]) for r in groups) == 3900
        overall = sum(float(r["R1"]) * int(r["n"]) for r in groups) / 3900
        assert isclose(overall, scores["SALAD322", "long", "31"])
    print(f"Checks passed. SALAD L=31 blocked Recall@1 = {overall:.2f}%")


if __name__ == "__main__":
    check()
