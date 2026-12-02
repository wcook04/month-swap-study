"""Read the two answer-recovery ratios in the released Circuit-Diff dose table."""

import csv
from io import StringIO
from pathlib import Path

from .sources import PinnedSource, digest, require


DOSES = PinnedSource(
    "circuit-diff-doses.csv",
    "https://huggingface.co/datasets/edwardF8/Circuit-Diff-paper-data/resolve/"
    "a204fe9bd9b7a927c94ca0b4fd49163fb4ac1637/tables/score-ablation/bands_pooled.csv",
    "172bcfac53d340f87bf8f62f083a72a874034d2c4df832016005f6f2acc2b0a6",
)


def audit_circuit_diff(data_dir: Path):
    raw = (data_dir / DOSES.filename).read_bytes()
    require(digest(raw) == DOSES.sha256, "Unexpected Circuit-Diff dose table")
    groups = set()
    qualifying = set()
    counts = {arm: {"primary_recovered": 0, "other_opposed": 0} for arm in (1, 2, 3)}
    joint = []
    edits = set()
    reader = csv.DictReader(StringIO(raw.decode("utf-8")))
    for row in reader:
        arm = int(row["arm"])
        edits.add(row["edit_id"])
        group = (row["edit_id"], row["prompt"], row["side"], row["group_id"], arm)
        top = row["kind"] == "top"
        if top:
            groups.add(group)
        if float(row["lam"]) == 0 or float(row["kl"]) > 1:
            continue
        primary = float(row["R_primary"])
        other = float(row["R_new"] if arm == 3 else row["R_old"])
        if primary >= 1:
            if top:
                qualifying.add(group)
                counts[arm]["primary_recovered"] += 1
                counts[arm]["other_opposed"] += int(other < 0)
            if other >= 1:
                joint.append({"csv_line": reader.line_num, **row})
    return {
        "source": DOSES.receipt(), "edits": len(edits), "rows": reader.line_num - 1,
        "top_configurations": len(groups), "qualifying_top_configurations": len(qualifying),
        "top_doses_by_arm": counts, "joint_recoveries_all_kinds": joint,
    }
