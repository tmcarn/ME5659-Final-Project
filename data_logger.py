"""Simple time-series logger for state and controller output data."""

import os
from datetime import datetime

import numpy as np


class DataLogger:
    """
    Records time, state vector, and controller output at each control step.

    Usage:
        logger = DataLogger()
        logger.log(data.time, state, tau)
        ...
        logger.plot()     # writes logs/run_YYYYmmdd_HHMMSS.png
    """

    def __init__(self,
                 state_names=("x", "theta", "x_dot", "theta_dot"),
                 output_names=("tau",),
                 log_dir="logs"):
        self.state_names = list(state_names)
        self.output_names = list(output_names)
        self.log_dir = log_dir
        self.clear()

    def clear(self):
        self._t = []
        self._x = []
        self._x_est = []
        self._ref = []
        self._u = []

    def __len__(self):
        return len(self._t)

    def log(self, t, state, output, est_state=None, ref=None):
        """
        Record one sample. `state` and `output` may be scalars or arrays.

        `est_state` (optional) is the estimated state vector, same size as
        `state`. Use NaN for any component that is not estimated.
        `ref` (optional) is the desired state, same size as `state`; it is
        plotted and used as the target for the MSE metric (default 0).
        """
        state = np.atleast_1d(np.asarray(state, dtype=float)).copy()
        output = np.atleast_1d(np.asarray(output, dtype=float)).copy()
        if est_state is None:
            est_state = np.full(state.shape, np.nan)
        else:
            est_state = np.atleast_1d(np.asarray(est_state, dtype=float)).copy()
        if ref is None:
            ref = np.zeros(state.shape)
        else:
            ref = np.atleast_1d(np.asarray(ref, dtype=float)).copy()
        if ref.size != len(self.state_names):
            raise ValueError(f"Expected {len(self.state_names)} reference states, got {ref.size}")

        if state.size != len(self.state_names):
            raise ValueError(f"Expected {len(self.state_names)} states, got {state.size}")
        if est_state.size != len(self.state_names):
            raise ValueError(f"Expected {len(self.state_names)} estimated states, got {est_state.size}")
        if output.size != len(self.output_names):
            raise ValueError(f"Expected {len(self.output_names)} outputs, got {output.size}")

        self._t.append(float(t))
        self._x.append(state)
        self._x_est.append(est_state)
        self._ref.append(ref)
        self._u.append(output)

    def as_arrays(self):
        """Return (t, X, X_est, U) with shapes (N,), (N, n_states), (N, n_states), (N, n_outputs)."""
        n_x, n_u = len(self.state_names), len(self.output_names)
        t = np.array(self._t)
        X = np.array(self._x) if self._x else np.empty((0, n_x))
        X_est = np.array(self._x_est) if self._x_est else np.empty((0, n_x))
        U = np.array(self._u) if self._u else np.empty((0, n_u))
        return t, X, X_est, U

    def metrics(self, x_des=None):
        """
        Performance metrics over the logged window.

        mse[name]   : mean((x_i - x_des_i)^2) for each state (in the logged units)
        effort      : control effort  J_u = integral of u^2 dt  (sum over outputs)

        x_des: constant desired state; if None, the logged `ref` is used.
        """
        t, X, _, U = self.as_arrays()
        if x_des is None:
            x_des = np.array(self._ref)
        err = X - np.asarray(x_des, dtype=float)
        mse = {name: float(np.mean(err[:, i] ** 2)) for i, name in enumerate(self.state_names)}

        # u is held constant between samples (ZOH): rectangle rule
        dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.0))
        effort = float(np.sum((U ** 2).sum(axis=1) * dt))

        return {"mse": mse, "effort": effort, "duration": float(t[-1] - t[0])}

    def print_metrics(self, metrics):
        print(f"--- Metrics over {metrics['duration']:.2f} s ---")
        for name, v in metrics["mse"].items():
            print(f"  MSE {name:16s} {v:.3e}")
        print(f"  Effort  int(u^2)dt   {metrics['effort']:.3f}")

    def plot(self, path=None, t_max=None, ylims=None, metrics=None, spans=None):
        """
        Save a plot of each state and output vs. time to a PNG. Returns the path.

        t_max: fix the time axis to [0, t_max] (same window for every run).
        ylims: optional {name: (lo, hi)} to fix each subplot's y-axis, so plots
               from different runs share the same scale.
        metrics: optional dict from metrics(); MSE is shown on each state's
                 subplot and the effort on the output subplot.
        spans: optional list of (t_start, t_end, label) time windows, shaded on
               every subplot (e.g. when a disturbance force is applied).

        Uses matplotlib's Figure directly (no pyplot / GUI backend), so it is
        safe to call from mjpython's worker thread.
        """
        from matplotlib.figure import Figure

        if path is None:
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.log_dir, f"run_{stamp}.png")

        t, X, X_est, U = self.as_arrays()
        names = self.state_names + self.output_names
        cols = np.hstack([X, U])
        n_x = len(self.state_names)
        R = np.array(self._ref) if self._ref else np.zeros((0, n_x))

        fig = Figure(figsize=(8, 1.8 * len(names)))
        axes = np.atleast_1d(fig.subplots(len(names), 1, sharex=True))
        for i, (ax, name) in enumerate(zip(axes, names)):
            # Shaded time windows (e.g. disturbance push), labeled on the top subplot
            for t0, t1, span_label in (spans or []):
                ax.axvspan(t0, t1, color="C3", alpha=0.2, lw=0,
                           label=span_label if i == 0 else None)
                for tb in (t0, t1):
                    ax.axvline(tb, color="C3", lw=0.8, ls=":")
            # Estimate, if this state has one
            if i < n_x and not np.all(np.isnan(X_est[:, i])):
                ax.plot(t, X_est[:, i], color="C1", linewidth=0.8, label="estimated")
            # Reference, if it is ever nonzero
            if i < n_x and np.any(R[:, i] != 0):
                ax.plot(t, R[:, i], "k--", linewidth=1.0, label="reference")
            # Actual drawn last so it sits on top
            ax.plot(t, cols[:, i], color="C0", zorder=3, label="actual")
            if (i < n_x and (not np.all(np.isnan(X_est[:, i])) or np.any(R[:, i] != 0))) \
                    or (i == 0 and spans):
                ax.legend(loc="upper right", fontsize=8)
            ax.set_ylabel(name)
            if metrics is not None:
                if i < n_x:
                    label = f"MSE = {metrics['mse'][name]:.2e}"
                else:
                    label = f"$\\int u^2 dt$ = {metrics['effort']:.3f}"
                ax.text(0.01, 0.95, label, transform=ax.transAxes, fontsize=8,
                        va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.8))
            if ylims and name in ylims:
                ax.set_ylim(*ylims[name])
            ax.grid(True, alpha=0.3)
        if t_max is not None:
            axes[-1].set_xlim(0, t_max)
        axes[-1].set_xlabel("time [s]")
        fig.tight_layout()
        fig.savefig(path, dpi=120)

        print(f"Saved plot to {path}")
        return path
