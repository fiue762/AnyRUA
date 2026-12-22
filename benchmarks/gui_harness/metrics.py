"""Post-hoc diagnostics only. Never used to condition the model or select a task."""

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent


def summarize(row):
    d = json.loads((root / "clips" / row["trial"] / "report.json").read_text())
    sent = [t for t in d["turns"] if t.get("status") == "sent"]
    last = None
    repeat = 0
    z = []
    unchanged = 0
    for t in sent:
        events = d["events"][t["event_start"] : t["event_end"]]
        line = t["action"]
        target = line
        if line.split()[0] in ("hover", "click", "drag"):
            x, y = next(e[2:] for e in events if e[1] == "release")
            target = (line.split()[0], x, y)
        if target == last:
            repeat += 1
        last = target
        if "after" in t:
            before = t["prompt"]
            after = t["after"]

            def xyz(arm):
                return arm.get("tcp_mm") if "tcp_mm" in arm else [round(x * 10) for x in arm["TCP_XYZ_cm"]]

            if before["active"] == after["active"] and all(
                xyz(v) == xyz(after["arms"][k]) and v["open_pct"] == after["arms"][k]["open_pct"]
                for k, v in before["arms"].items()
            ):
                unchanged += 1
        if line.startswith("drag_z "):
            (x1, y1), (x2, y2) = next(e[2:] for e in events if e[1] == "drag_z")
            assert x1 == x2
            raw = (y1 - y2) * 300 / d["layout"]["head"][3]
            z.append(abs(max(-150, min(150, raw)) - 10 * float(line.split()[1])))
    return dict(
        trial=row["trial"],
        stage=row["stage"],
        variant=row["variant"],
        outcome=row["success"],
        stop=row["stop"],
        submitted=len(sent),
        repeated_endpoint=repeat,
        stable_readout=unchanged,
        motions_with_readout=sum("after" in t for t in sent),
        z_pixels=len(z),
        max_z_rounding_error_mm=max(z) if z else None,
        api_seconds=sum(
            q["received"] - q.get("issued", q["sent"])
            for t in d["turns"]
            for call in (
                ([t["planning"]] if "planning" in t else [])
                + [t]
                + ([t["verify"]] if "verify" in t else [])
            )
            for q in call["requests"]
        ),
        wall_seconds=row.get("duration"),
    )


def main():
    trials = json.loads((root / "checks/trials.json").read_text())
    data = [summarize(t) for t in trials]
    with (root / "checks/diagnostics.csv").open("w", newline="") as f:
        if not data:
            return
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    groups = defaultdict(list)
    for row in data:
        groups[row["stage"], row["variant"]].append(row)
    for (stage, variant), group in sorted(groups.items()):
        durations = [t["wall_seconds"] for t in group if t["wall_seconds"] is not None]
        print(
            stage,
            variant,
            len(group),
            {
                k: sum(t[k] for t in group)
                for k in [
                    "submitted",
                    "repeated_endpoint",
                    "stable_readout",
                    "motions_with_readout",
                    "z_pixels",
                ]
            },
            "median_s",
            st.median(durations) if durations else None,
            "worst_mm",
            max(t["max_z_rounding_error_mm"] or 0 for t in group),
        )


if __name__ == "__main__":
    main()
