"""Aggregate paired planner logs with independent validation under a shared time limit."""
import argparse
import csv
from math import isfinite
from statistics import mean

CELLS = (("VAMP", "TOPPRA"), ("VAMP", "Direct"), ("Ours", "TOPPRA"), ("Ours", "Direct"))


def summarize(rows, limit_ms=200.0):
    groups = {key: {} for key in CELLS}
    for row in rows:
        cell = groups[row["search"], row["timing"]]
        request = row["request"]
        plan, full = float(row["plan_ms"]), float(row["full_ms"])
        if not request or request in cell or not 0 <= plan <= full or not isfinite(full):
            raise ValueError(f"Invalid request, duplicate or inconsistent time: {request}")
        if row["validated"] not in ("0", "1"):
            raise ValueError("validated must be 0 or 1")
        cell[request] = (row["validated"] == "1", plan, full)
    ids = groups[CELLS[0]].keys()
    if not ids or any(cell.keys() != ids for cell in groups.values()):
        raise ValueError("Provide identical, nonempty request IDs in all four cells")
    for (search, timing), cell in groups.items():
        plans = sum(ok and plan <= limit_ms for ok, plan, _ in cell.values())
        passes = sum(ok and full <= limit_ms for ok, _, full in cell.values())
        yield search, timing, len(ids), plans, passes, mean(x[1] for x in cell.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", help="One robot, one row per request and configuration")
    with open(parser.parse_args().log, encoding="utf-8", newline="") as src:
        print("search,timing,requests,plan_pass,full_pass,mean_plan_ms")
        for *fields, ms in summarize(csv.DictReader(src)):
            print(*fields, f"{ms:.3f}", sep=",")
