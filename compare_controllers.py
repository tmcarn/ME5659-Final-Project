"""
Run balancing_bot_env.py once per controller and tabulate MSE and int(u^2)dt.

Edit RUNS / SCENARIOS below to change the comparison, then:
    python compare_controllers.py
The table is printed and saved to logs/compare_<time>.md
"""

import os
import re
import subprocess
import sys
from datetime import datetime

# Table row name -> extra arguments for balancing_bot_env.py
RUNS = {
    "Direct feedback": ["--controller", "direct"],
    "Luenberger observer": ["--controller", "observer"],
    "Disturbance observer": ["--controller", "disturbance"],
    "Integral action": ["--controller", "integral"],
}
# Scenario name -> arguments shared by every controller in that scenario.
# Each scenario produces its own table.
SCENARIOS = {
    "Balancing": ["--t-plot", "5"],
    "Reference tracking (1 m ramp over 4 s)": ["--step", "1.0", "--ramp-time", "1",
                                               "--t-plot", "5"],
    "Standard push (10 N for 0.1 s at t = 1 s)": ["--push", "10", "--push-duration", "0.1",
                                                  "--push-time", "1", 
                                                  "--t-plot", "5"],
}

# Max push search: largest force [N] (for PUSH_DURATION, forward) each controller
# survives without falling. Bisection between PUSH_LO (must survive) and PUSH_HI.
PUSH_DURATION = 0.1   # s
PUSH_LO, PUSH_HI = 0.0, 15.0
PUSH_TOL = 0.25       # N, stop when the bracket is this narrow


def run(args, common):
    """Run one sim and parse the metrics it prints: {"MSE x [m]": ..., "effort": ...}."""
    cmd = [sys.executable, "balancing_bot_env.py", *args, *common, "--headless"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    metrics = {f"MSE {name}": float(val)
               for name, val in re.findall(r"^\s*MSE (.+?)\s+([-\d.e+]+)$", out, re.M)}
    effort = re.search(r"int\(u\^2\)dt\s+([-\d.e+]+)", out)
    if effort:
        metrics["int(u^2)dt"] = float(effort.group(1))
    metrics["fell"] = "FELL" in out
    return metrics


def survives(args, force):
    """True if the robot stays up after a forward push of `force` N."""
    common = ["--push", str(force), "--push-duration", str(PUSH_DURATION),
              "--t-plot", "5", "--no-plot"]
    return not run(args, common)["fell"]


def max_push(args, lo=PUSH_LO, hi=PUSH_HI, tol=PUSH_TOL):
    """Bisection for the largest survivable push. Returns (force, capped) where
    capped = True if the robot survived even PUSH_HI."""
    if survives(args, hi):
        return hi, True
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if survives(args, mid):
            lo = mid
        else:
            hi = mid
    return lo, False


def make_table(title, common, results):
    """Markdown table for one scenario."""
    columns = [c for c in next(iter(results.values())).keys() if c != "fell"]
    lines = [f"## {title}", f"Args: {' '.join(common)}", "",
             "| Controller | " + " | ".join(columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for name, m in results.items():
        label = name + (" (fell)" if m.get("fell") else "")
        lines.append(f"| {label} | " + " | ".join(f"{m.get(c, float('nan')):.3e}" for c in columns) + " |")
    return "\n".join(lines)


def compare(runs=RUNS, scenarios=SCENARIOS):
    results, tables = {}, []
    for title, common in scenarios.items():
        results[title] = {name: run(args, common) for name, args in runs.items()}
        tables.append(make_table(title, common, results[title]))
        print(tables[-1] + "\n")

    # Max push each controller survives
    lines = [f"## Max push (forward, {PUSH_DURATION:g} s at t = 2 s)", "",
             "| Controller | Max force [N] | Impulse [N s] |", "|---|---|---|"]
    results["max_push"] = {}
    for name, args in runs.items():
        force, capped = max_push(args)
        results["max_push"][name] = force
        f_str = f"> {force:.1f}" if capped else f"{force:.1f}"
        lines.append(f"| {name} | {f_str} | {force * PUSH_DURATION:.2f} |")
    tables.append("\n".join(lines))
    print(tables[-1] + "\n")

    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    with open(path, "w") as f:
        f.write("\n\n".join(tables) + "\n")
    print(f"Saved to {path}")
    return results


if __name__ == "__main__":
    compare()
