"""
Run balancing_bot_env.py once per controller and tabulate MSE and int(u^2)dt.

Edit RUNS / SCENARIOS below to change the comparison, then:
    python compare_controllers.py
Outputs (a re-run overwrites plots and videos of the same test and controller):
    logs/tables/compare_<time>.md               all tables
    logs/plots/<test>/<controller>.png          one plot per run
    logs/plots/<test>/all_controllers.png       overlay of all controllers
    logs/videos/<test>/<controller>.mp4         one video per run
where <test> is e.g. balance, step1m_ramp1s or push10N.
"""

import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime

import numpy as np

# Table row name -> extra arguments for balancing_bot_env.py
RUNS = {
    "Cascade PID": ["--controller", "pid"],
    "Direct feedback": ["--controller", "direct"],
    "Luenberger observer": ["--controller", "observer"],
    "Disturbance observer": ["--controller", "disturbance"],
    "Integral action": ["--controller", "integral"],
}

# Scenario name -> arguments shared by every controller in that scenario.
# Each scenario produces its own table.
SCENARIOS = {
    "Balancing": ["--t-plot", "5"],
    "Reference tracking (1 m ramp over 1 s)": ["--step", "1.0", "--ramp-time", "1",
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

# Record a video of every scenario run (not the max push search), saved as
# logs/videos/<test>/<controller>.mp4
RECORD_VIDEO = True


def run(args, common, data_path=None, video=False):
    """Run one sim and parse the metrics it prints: {"MSE x [m]": ..., "effort": ...}.
    If data_path is given, the time histories are also saved there (.npz). The sim
    saves its own plot to logs/plots/<test>/ and, with video=True, its video to
    logs/videos/<test>/; <test> is returned under the key "test"."""
    cmd = [sys.executable, "balancing_bot_env.py", *args, *common, "--headless"]
    if data_path:
        cmd += ["--save-data", data_path]
    if video:
        cmd += ["--video"]
        if "--step" in common:  # robot travels: use the wide camera
            cmd += ["--video-camera", "side_wide"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    metrics = {f"MSE {name}": float(val)
               for name, val in re.findall(r"^\s*MSE (.+?)\s+([-\d.e+]+)$", out, re.M)}
    effort = re.search(r"int\(u\^2\)dt\s+([-\d.e+]+)", out)
    if effort:
        metrics["int(u^2)dt"] = float(effort.group(1))
    metrics["fell"] = "FELL" in out
    test = re.search(r"^Test: (\S+)", out, re.M)
    metrics["test"] = test.group(1) if test else "unknown"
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
    columns = [c for c in next(iter(results.values())).keys() if c not in ("fell", "test")]
    lines = [f"## {title}", f"Args: {' '.join(common)}", "",
             "| Controller | " + " | ".join(columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for name, m in results.items():
        label = name + (" (fell)" if m.get("fell") else "")
        lines.append(f"| {label} | " + " | ".join(f"{m.get(c, float('nan')):.3e}" for c in columns) + " |")
    return "\n".join(lines)


def arg_value(common, flag, default=0.0):
    """Value after `flag` in an argument list, as a float."""
    return float(common[common.index(flag) + 1]) if flag in common else default


def plot_overlay(title, common, data, path):
    """One figure per scenario: each state and V vs time, one line per controller."""
    from matplotlib.figure import Figure

    names = list(next(iter(data.values()))["names"])
    t_max = arg_value(common, "--t-plot", 5.0)
    fig = Figure(figsize=(8, 1.8 * len(names)))
    axes = fig.subplots(len(names), 1, sharex=True)

    push = arg_value(common, "--push")
    for i, (ax, name) in enumerate(zip(axes, names)):
        # Push window, if this scenario has one
        if push != 0.0:
            t0 = arg_value(common, "--push-time", 2.0)
            t1 = t0 + arg_value(common, "--push-duration", 0.1)
            ax.axvspan(t0, t1, color="C3", alpha=0.2, lw=0,
                       label=f"push {push:g} N" if i == 0 else None)
        # Reference (same for every controller), if it is ever nonzero
        first = next(iter(data.values()))
        if i < first["R"].shape[1] and np.any(first["R"][:, i] != 0):
            ax.plot(first["t"], first["R"][:, i], "k--", lw=1.0, label="reference")
        # One line per controller: true state, or the voltage on the last subplot
        for k, (ctrl, d) in enumerate(data.items()):
            y = d["X"][:, i] if i < d["X"].shape[1] else d["U"][:, i - d["X"].shape[1]]
            ax.plot(d["t"], y, color=f"C{k if k < 3 else k + 1}", lw=1.2,
                    label=ctrl if i == 0 else None)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlim(0, t_max)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved overlay plot to {path}")


def compare(runs=RUNS, scenarios=SCENARIOS):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results, tables = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for s, (title, common) in enumerate(scenarios.items()):
            results[title], data = {}, {}
            for c, (name, args) in enumerate(runs.items()):
                data_path = os.path.join(tmp, f"{s}_{c}.npz")
                results[title][name] = run(args, common, data_path, video=RECORD_VIDEO)
                if os.path.exists(data_path):
                    data[name] = dict(np.load(data_path))
            tables.append(make_table(title, common, results[title]))
            print(tables[-1] + "\n")
            if data:
                # Next to the per-controller plots of the same test
                test = next(iter(results[title].values()))["test"]
                plot_dir = os.path.join("logs", "plots", test)
                os.makedirs(plot_dir, exist_ok=True)
                plot_overlay(title, common, data, os.path.join(plot_dir, "all_controllers.png"))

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

    os.makedirs(os.path.join("logs", "tables"), exist_ok=True)
    path = os.path.join("logs", "tables", f"compare_{stamp}.md")
    with open(path, "w") as f:
        f.write("\n\n".join(tables) + "\n")
    print(f"Saved to {path}")
    return results


if __name__ == "__main__":
    compare()
