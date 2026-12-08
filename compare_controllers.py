"""
Run balancing_bot_env.py once per controller and tabulate MSE and int(u^2)dt.

Edit RUNS / SCENARIOS below to change the comparison, then:
    python compare_controllers.py
The table is printed and saved to logs/compare_<time>.md
"""

import os
import re
import subprocess
from datetime import datetime

# Table row name -> extra arguments for balancing_bot_env.py
RUNS = {
    "Direct feedback": ["--controller", "direct"],
    "Luenberger observer": ["--controller", "observer"],
    "Disturbance observer": ["--controller", "disturbance"],
}
# Scenario name -> arguments shared by every controller in that scenario.
# Each scenario produces its own table.
SCENARIOS = {
    "Balancing": ["--t-plot", "5"],
    "Reference tracking (1 m ramp over 4 s)": ["--step", "1.0", "--ramp-time", "1",
                                               "--t-plot", "5"],
}


def run(args, common):
    """Run one sim and parse the metrics it prints: {"MSE x [m]": ..., "effort": ...}."""
    cmd = ["mjpython", "balancing_bot_env.py", *args, *common, "--auto-close"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    metrics = {f"MSE {name}": float(val)
               for name, val in re.findall(r"^\s*MSE (.+?)\s+([-\d.e+]+)$", out, re.M)}
    effort = re.search(r"int\(u\^2\)dt\s+([-\d.e+]+)", out)
    if effort:
        metrics["int(u^2)dt"] = float(effort.group(1))
    return metrics


def make_table(title, common, results):
    """Markdown table for one scenario."""
    columns = list(next(iter(results.values())).keys())
    lines = [f"## {title}", f"Args: {' '.join(common)}", "",
             "| Controller | " + " | ".join(columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for name, m in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{m.get(c, float('nan')):.3e}" for c in columns) + " |")
    return "\n".join(lines)


def compare(runs=RUNS, scenarios=SCENARIOS):
    results, tables = {}, []
    for title, common in scenarios.items():
        results[title] = {name: run(args, common) for name, args in runs.items()}
        tables.append(make_table(title, common, results[title]))
        print(tables[-1] + "\n")

    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    with open(path, "w") as f:
        f.write("\n\n".join(tables) + "\n")
    print(f"Saved to {path}")
    return results


if __name__ == "__main__":
    compare()
