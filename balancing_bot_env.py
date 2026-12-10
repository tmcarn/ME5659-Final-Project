from math import tau
import math

import mujoco
import mujoco.viewer
import time
import numpy as np

from scipy.linalg import solve_discrete_are

from data_logger import DataLogger

# Encoder resolution
TICKS_PER_REV = 1976   # counts per WHEEL revolution (real encoder)
WHEEL_RADIUS = 0.0375   # m (7.5 cm diameter wheel)


class PyClopsEnv():
    def __init__(self, xml_path="./balancing_bot/scene_dc.xml", seed=None):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        # Populate sensor data for t=0 (otherwise it is all zeros until the first step)
        mujoco.mj_forward(self.model, self.data)

        # Previous encoder state for velocity estimation
        self.prev_right_pos = 0.0
        self.prev_left_pos = 0.0
        self.prev_right_vel = 0.0
        self.prev_left_vel = 0.0
        self.prev_time = 0.0
        
        # Complementary filter state for pitch
        self.pitch_estimate = 0.0
        self.prev_pitch_time = 0.0
        # Gyro trust. Time constant tau ~ dt*alpha/(1-alpha); alpha = tau/(tau + dt)
        # gives tau = 0.4 s at the 5 ms control rate. Recompute if TS changes!
        self.alpha = 0.988

        # MuJoCo stores the XML sensor `noise` attribute in model.sensor_noise
        # but does NOT apply it, so we add zero-mean Gaussian noise ourselves.
        self.rng = np.random.default_rng(seed)

    def read_sensor(self, name):
        """Read a MuJoCo sensor and add Gaussian noise with std from XML config."""
        sensor = self.data.sensor(name)
        reading = sensor.data.copy()
        std = self.model.sensor_noise[sensor.id]
        if std > 0:
            reading += self.rng.normal(0.0, std, size=reading.shape)
        return reading

    def read_encoder(self, name):
        """Encoder angle rounded to the nearest tick (like a real quadrature encoder)."""
        res = 2 * np.pi / TICKS_PER_REV
        angle = self.data.sensor(name).data[0]
        return np.round(angle / res) * res

    def get_imu(self):
        """Read simulated IMU data from MuJoCo sensors (with noise)."""
        accel = self.read_sensor("imu_accel")
        gyro = self.read_sensor("imu_gyro")
        return accel, gyro

    def get_encoders(self):
        """Read simulated wheel encoders (position only) and derive velocity."""
        # Positions from the jointpos sensors, quantized to encoder ticks
        right_pos = self.read_encoder("right_wheel_pos")
        left_pos = self.read_encoder("left_wheel_pos")
        t = self.data.time

        # Derive velocity via backward finite difference
        dt = t - self.prev_time
        if dt > 0:
            right_vel = (right_pos - self.prev_right_pos) / dt
            left_vel = (left_pos - self.prev_left_pos) / dt
        else:
            # First call, or called twice in one step: no new info, reuse last velocity
            right_vel = self.prev_right_vel
            left_vel = self.prev_left_vel

        # Update previous state
        self.prev_right_pos = right_pos
        self.prev_left_pos = left_pos
        self.prev_right_vel = right_vel
        self.prev_left_vel = left_vel
        self.prev_time = t

        return right_pos, left_pos, right_vel, left_vel

    def estimate_pitch(self):
        """Complementary filter: fuse accelerometer and gyro for pitch."""
        accel, gyro = self.get_imu()
        # Time since the last call (= the control period when called once per control tick)
        t = self.data.time
        dt = t - self.prev_pitch_time
        self.prev_pitch_time = t

        # Gravity vector-based pitch: no drift, but biased whenever the base accelerates
        accel_pitch = np.arctan2(accel[1], accel[2])

        # Trust the integrated gyro short-term, pull slowly toward the accel pitch long-term.
        # Call once per control tick: each call advances the filter by dt.
        self.pitch_estimate = (self.alpha * (self.pitch_estimate + gyro[0] * dt)
                               + (1 - self.alpha) * accel_pitch)

        return self.pitch_estimate

    def get_true_state(self):
        """Return the true state vector [x, theta, x_dot, theta_dot] from MuJoCo."""
        # Freejoint qpos: [x, y, z, qw, qx, qy, qz]
        quat = self.data.qpos[3:7]  # [w, x, y, z]
        w, x, y, z = quat

        # Extract pitch (rotation about x-axis) from quaternion
        pitch = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))

        # Pitch rate directly from freejoint qvel: [vx, vy, vz, wx, wy, wz]
        pitch_rate = self.data.qvel[3]

        # Absolute wheel angle and rate from encoders
        right_pos = self.data.qpos[-2]
        left_pos = self.data.qpos[-1]
        right_vel = self.data.qvel[-2]
        left_vel = self.data.qvel[-1]

        psi = (right_pos - left_pos) / 2.0
        dpsi = (right_vel - left_vel) / 2.0

        phi = psi + pitch
        dphi = dpsi + pitch_rate

        return np.array([phi, pitch, dphi, pitch_rate])


    def estimate_state(self):
        """Build state vector [x, theta, x_dot, theta_dot] from sensors."""
        _, gyro = self.get_imu()
        right_pos, left_pos, right_vel, left_vel = self.get_encoders()

        # Pitch from accelerometer gravity vector, pitch rate straight from gyro
        # (rotation about the x-axis, matching qvel[3] in get_true_state)
        theta = self.estimate_pitch()
        dtheta = gyro[0]

        # Encoders measure wheel angle RELATIVE to the body (psi). The model state
        # is the ABSOLUTE wheel angle phi (x = r*phi), so phi = psi + theta.
        # Right joint axis = +pitch axis, left joint axis is flipped (see params.json
        # joint_sign), so average right - left.
        psi = (right_pos - left_pos) / 2.0
        dpsi = (right_vel - left_vel) / 2.0

        # Absolute wheel angle (MATLAB state), x = r*phi
        phi = psi + theta
        dphi = dpsi + dtheta

        return np.array([phi, theta, dphi, dtheta])

    def lqr_control(self, state, x_des, K):
        """Compute control input: u = -K @ (state - x_des)"""
        error = state - x_des
        u = -K @ error
        return u

    def apply_control(self, u):
        """Apply motor VOLTAGE u to both wheels (left joint axis is flipped).

        The full voltage goes to each motor (the 2x for two motors is already
        inside the model).
        """
        self.data.ctrl[0] = u
        self.data.ctrl[1] = -u

class PIDController:
    def __init__(self, kp, ki, kd, limit=5.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = limit
        self.integral = 0.0
        self.prev_error = 0.0
 
    def compute(self, error, dt):
        if dt <= 0:
            return 0.0
 
        self.integral += error * dt

        # Anti-windup clamp
        self.integral = np.clip(self.integral, -self.limit / self.ki if self.ki != 0 else 0,
                                                self.limit / self.ki if self.ki != 0 else 0)
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
 
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.clip(output, -self.limit, self.limit)

class LinearStateFeedbackController:
    '''
    A simple linear state feedback controller: u = -K @ (x - x_des)
    where K is the gain matrix, x is the current state, and x_des is the desired state.

    (Could be LQR or Pole placement gains, etc.)
    '''
    def __init__(self, K, limit=5.0, G=0.0):
        self.K = K
        self.limit = limit
        self.G = G  # reference feedforward gain, u = -K x + G r

    def compute_control(self, state, r=0.0):
        """u = -K x + G r, with r the reference forward position [m]."""
        u = -self.K @ state + self.G * r
        return float(np.clip(u, -self.limit, self.limit))

class ObserverBasedController(LinearStateFeedbackController):
    """Discrete-time observer-based controller (predictor-form Luenberger observer).

    Call compute_control once per control period TS; hold u in between (ZOH).
    """
    TS = 0.005   # s, control period the matrices below were designed for

    def __init__(self, limit=5.0, K=None):
        """K: state-feedback gain; defaults to the pole-placement Kd below."""
        # From MATLAB/balbot_linearized_model_dc.m, x = [phi, theta, dphi, dtheta]
        # ZOH discretization of the linearized model, Ts = 0.005 s
        self.Ad = np.array([[1, -0.0002315370088, 0.004708864987, 0.0002907302776],
                            [0, 1.000883536, 0.0001175812836, 0.004883898807],
                            [0, -0.0837279682, 0.8868069115, 0.1129615515],
                            [0, 0.3498725044, 0.04572192431, 0.9551616121]])
        self.Bd = np.array([0.0009597857562, -0.0003876306052,
                            0.3731640279, -0.1507316186])   # 1-D, input = voltage

        # y = [psi (encoders), theta (comp. filter), dpsi (encoder finite difference), dtheta (gyro)]
        self.C = np.array([[1, -1, 0, 0],
                           [0, 1, 0, 0],
                           [0, 0, 1, -1],
                           [0, 0, 0, 1]])

        super().__init__(np.asarray(K, dtype=float), limit)

        # Observer gain, poles [-125 -120 -85 -500] on [phi, theta, dphi, dtheta]
        # (-500 on dtheta: trust the gyro almost directly)
        self.Ld = np.array([[0.4647385715, 0.4645070345, 0.004708864987, 0.004999595265],
                            [0, 0.4520719003, 0.0001175812836, 0.005001480091],
                            [0, -0.0837279682, 0.2330371264, 0.3459986779],
                            [0, 0.3498725044, 0.04572192431, 0.9187985377]])

        self.x_hat = np.zeros(self.Ad.shape[0])  # Estimated state

    def compute_control(self, x, r=0.0):
        """One control tick: u from the current estimate, then advance the observer.

        u = -K x_hat + G r
        x_hat[k+1] = Ad*x_hat[k] + Bd*u[k] + Ld*(y[k] - C*x_hat[k])
        """
        y = self.C @ x  # Raw measurements [psi, theta, dpsi, dtheta]
        u = float(np.clip(-self.K @ self.x_hat + self.G * r, -self.limit, self.limit))
        self.x_hat = (self.Ad @ self.x_hat + self.Bd * u
                      + self.Ld @ (y - self.C @ self.x_hat))
        return u


class IntegralObserverController(ObserverBasedController):
    """Luenberger observer + state feedback with integral action on wheel position.

    z[k+1] = z[k] + TS*(phi_hat[k] - phi_ref[k]),   phi_ref = r / WHEEL_RADIUS
    u[k]   = -K x_hat[k] - Ki z[k] + G r[k]

    K and Ki are designed together (MATLAB: "Pole Placement with Integral Action"),
    poles [-5.1 -5.2 -25.1 -25.2] plus the integrator pole at -2. Anti-windup: z is
    frozen while u is saturated.
    """
    # From MATLAB/balbot_linearized_model_dc.m (KI, Ki)
    K_INT = np.array([-5.925889629, -54.58074289, -2.267100083, -6.438627623])
    KI_INT = -6.090531135

    def __init__(self, limit=5.0, K=None, Ki=None):
        """K, Ki default to the jointly designed gains above."""
        super().__init__(limit=limit, K=self.K_INT if K is None else K)
        self.Ki = self.KI_INT if Ki is None else Ki
        self.z = 0.0  # integrated position error [rad s]

    def compute_control(self, x, r=0.0):
        """One control tick: u from the current estimate, then advance z and the observer."""
        y = self.C @ x  # Raw measurements [psi, theta, dpsi, dtheta]
        u_unsat = -self.K @ self.x_hat - self.Ki * self.z + self.G * r
        u = float(np.clip(u_unsat, -self.limit, self.limit))

        # Anti-windup: only integrate while u is not saturated
        if abs(u_unsat) < self.limit:
            self.z += self.TS * (self.x_hat[0] - r / WHEEL_RADIUS)

        self.x_hat = (self.Ad @ self.x_hat + self.Bd * u
                      + self.Ld @ (y - self.C @ self.x_hat))
        return u


class DisturbanceObserverController(ObserverBasedController):
    """Observer-based controller with an input-disturbance state.

    Unmodeled friction, driver dead zone and motor-constant errors act at the
    motor, so they are lumped into a voltage-equivalent disturbance d with
    d[k+1] = d[k]:   x[k+1] = Ad x[k] + Bd (u[k] + d[k]).
    The augmented observer estimates xo = [phi, theta, dphi, dtheta, d], and the
    controller cancels the estimate:  u = -K x_hat - d_hat + G r.
    """

    def __init__(self, limit=5.0, K=None, cancel=True):
        """cancel: subtract d_hat from u (False = estimate d only)."""
        super().__init__(limit=limit, K=K)
        self.cancel = cancel

        # Augmented model, from MATLAB/balbot_linearized_model_dc.m (Disturbance Observer)
        self.Ao = np.zeros((5, 5))
        self.Ao[:4, :4] = self.Ad
        self.Ao[:4, 4] = self.Bd
        self.Ao[4, 4] = 1.0
        self.Bo = np.append(self.Bd, 0.0)
        self.Co = np.hstack([self.C, np.zeros((4, 1))])

        # Observer gain, poles [-125 -120 -85 -500] on the states and -50 on d.
        # Slower d poles (< ~-35) make place() feed encoder-velocity noise into
        # theta_hat and the robot falls; -50 was best in a MuJoCo sweep.
        self.Ldo = np.array([[0.4512129854, 0.4505354578, 0.01015418667, 0.008245395852],
                             [-0.0005477189199, 0.2216299844, -0.004540198351, 0.002225110803],
                             [0.01617167128, -0.07512333544, 1.038715124, 0.8741092129],
                             [-0.006532200333, 0.3463968472, -0.2318455377, 0.3001720786],
                             [0.02004605185, 0.01089663006, 0.7322027621, 0.4364451349]])

        self.xo_hat = np.zeros(5)   # [phi, theta, dphi, dtheta, d]
        self.x_hat = self.xo_hat[:4]
        self.d_hat = 0.0

    def compute_control(self, x, r=0.0):
        """One control tick: u from the current estimate, then advance the observer.

        u = -K x_hat - d_hat + G r
        xo_hat[k+1] = Ao*xo_hat[k] + Bo*u[k] + Ldo*(y[k] - Co*xo_hat[k])
        """
        y = self.C @ x  # Raw measurements [psi, theta, dpsi, dtheta]
        u = -self.K @ self.x_hat + self.G * r
        if self.cancel:
            u -= self.d_hat
        u = float(np.clip(u, -self.limit, self.limit))
        self.xo_hat = (self.Ao @ self.xo_hat + self.Bo * u
                       + self.Ldo @ (y - self.Co @ self.xo_hat))
        self.x_hat = self.xo_hat[:4]
        self.d_hat = float(self.xo_hat[4])
        return u



if __name__ == "__main__":
    import argparse
    import contextlib
    import os
    from datetime import datetime

    parser = argparse.ArgumentParser(description="Pyclops balancing simulation")
    parser.add_argument("--controller",
                        choices=["observer", "direct", "disturbance", "disturbance-est",
                                 "integral"],
                        default="observer",
                        help="observer: discrete Luenberger observer; direct: u = -K x on "
                             "the sensor state; disturbance: observer with a disturbance "
                             "state, u = -K x_hat - d_hat; disturbance-est: same observer "
                             "but d_hat is only estimated, not cancelled; integral: "
                             "observer with integral action on position (its own K, Ki)")
    parser.add_argument("--true-state", action="store_true",
                        help="feed the TRUE MuJoCo state instead of the sensor "
                             "estimate (no noise, quantization or comp. filter)")
    parser.add_argument("--step", type=float, default=0.0, metavar="X_M",
                        help="reference step in forward position [m], e.g. --step 1.0 "
                             "(default 0: just balance)")
    parser.add_argument("--step-time", type=float, default=1.0, metavar="T_S",
                        help="time at which the reference step is applied [s] (default 1.0)")
    parser.add_argument("--ramp-time", type=float, default=0.0, metavar="T_S",
                        help="ramp the reference from 0 to --step over this many seconds, "
                             "starting at --step-time (default 0: pure step)")
    parser.add_argument("--t-plot", type=float, default=5.0, metavar="T_S",
                        help="length of the logged/plotted window [s] (default 5.0)")
    parser.add_argument("--auto-close", action="store_true",
                        help="close the viewer after --t-plot seconds (for scripted runs)")
    parser.add_argument("--headless", action="store_true",
                        help="run without the viewer, as fast as possible, for --t-plot "
                             "seconds (works with plain python, no mjpython needed)")
    parser.add_argument("--push", type=float, default=0.0, metavar="N",
                        help="disturbance force [N] on the body's center of mass, "
                             "+ = forward (default 0: no push)")
    parser.add_argument("--push-time", type=float, default=2.0, metavar="T_S",
                        help="time the push starts [s] (default 2.0)")
    parser.add_argument("--push-duration", type=float, default=0.1, metavar="T_S",
                        help="how long the push lasts [s] (default 0.1)")
    parser.add_argument("--no-plot", action="store_true",
                        help="don't save the plot (metrics are still printed)")
    args = parser.parse_args()

    K = np.array([-3.0605, -44.0770, -1.7432, -5.0844])  # state feedback gain for u = -K x
    U_LIMIT = 12.6        # V, battery voltage (= actuator ctrlrange)

    env = PyClopsEnv()
    model = env.model
    data = env.data

    # Controller runs every N_CTRL physics steps and holds u in between (ZOH)
    TS = ObserverBasedController.TS                 # s, control period
    N_CTRL = round(TS / model.opt.timestep)         # physics steps per control tick
    assert abs(N_CTRL * model.opt.timestep - TS) < 1e-12, \
        "TS must be a multiple of the MuJoCo timestep"

    # Reference feedforward gain G for u = -K x + G r, so that x = r_wheel*phi -> r.
    # At rest (upright, not moving) the only nonzero term of -K x is -k_phi*phi, and
    # the robot can sit at any phi (Ad*e1 = e1), so steady state needs k_phi*phi = G*r:
    #   G = k_phi / r_wheel
    G = K[0] / WHEEL_RADIUS
    # Check against the general formula G = 1 / (Cr (I - Ad + Bd K)^-1 Bd)
    _plant = ObserverBasedController(K=K)  # only for its Ad, Bd
    Cr = np.array([WHEEL_RADIUS, 0.0, 0.0, 0.0])
    assert np.isclose(G, 1.0 / (Cr @ np.linalg.solve(np.eye(4) - _plant.Ad + np.outer(_plant.Bd, K), _plant.Bd))), \
        "G = k_phi/r_wheel no longer matches the general formula (model changed?)"
    print(f"Reference gain G = {G:.4f} V/m")

    if args.controller == "observer":
        controller = ObserverBasedController(limit=U_LIMIT, K=K)  # same K as direct
    elif args.controller.startswith("disturbance"):
        controller = DisturbanceObserverController(limit=U_LIMIT, K=K,
                                                   cancel=(args.controller == "disturbance"))
    elif args.controller == "integral":
        controller = IntegralObserverController(limit=U_LIMIT)  # jointly designed K, Ki
    else:
        controller = LinearStateFeedbackController(K, limit=U_LIMIT)
    controller.G = G
    if args.controller == "integral":
        # Its K differs from the K above, so G = k_phi / r_wheel from its own K
        controller.G = controller.K[0] / WHEEL_RADIUS
        print(f"Integral controller: G = {controller.G:.4f} V/m, Ki = {controller.Ki:.4f}")
    # controller = PIDController(kp=20.0, ki=5, kd=2.0, limit=5.0)
    run_tag = args.controller + ("_true" if args.true_state else "")
    print(f"Controller: {args.controller}, state: {'true' if args.true_state else 'sensors'}")

    theta_des = 0.0  # Desired pitch angle

    # Plots: same time window and y-scales for every run, so runs are comparable.
    # The controller state uses wheel angle phi; for plotting it is converted to
    # linear displacement x = r*phi [m] and velocity x_dot = r*dphi [m/s].
    T_PLOT = args.t_plot  # s, only the first T_PLOT seconds are logged and plotted
    TO_LINEAR = np.array([WHEEL_RADIUS, 1.0, WHEEL_RADIUS, 1.0])  # [phi, theta, dphi, dtheta] -> [x, theta, x_dot, dtheta]
    PLOT_YLIMS = {"x [m]": (-0.02, 0.02),
                  "theta [rad]": (-0.04, 0.04),
                  "x_dot [m/s]": (-0.12, 0.12),
                  "dtheta [rad/s]": (-0.6, 0.6),
                  "V [V]": (-3.0, 3.0)}
    if args.step != 0.0:
        # Fixed scales for step runs, sized for the step
        s = args.step
        PLOT_YLIMS["x [m]"] = (min(0, s) - 0.2 * abs(s), max(0, s) + 0.2 * abs(s))
        PLOT_YLIMS["x_dot [m/s]"] = (-1.0, 1.0)
        PLOT_YLIMS["theta [rad]"] = (-0.3, 0.3)
        PLOT_YLIMS["dtheta [rad/s]"] = (-2.0, 2.0)
        PLOT_YLIMS["V [V]"] = (-U_LIMIT, U_LIMIT)
        run_tag += f"_step{s:g}m"
        if args.ramp_time > 0.0:
            run_tag += f"_ramp{args.ramp_time:g}s"
    if args.push != 0.0:
        run_tag += f"_push{args.push:g}N"
        PLOT_YLIMS = None  # push responses vary a lot with N: let matplotlib autoscale

    # Disturbance push: horizontal force on the body's center of mass. MuJoCo applies
    # xfrc_applied (world frame) at the body's COM; forward is world -y.
    BODY_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    def apply_push(t):
        active = args.push_time <= t < args.push_time + args.push_duration
        data.xfrc_applied[BODY_ID, :3] = [0.0, -args.push if active else 0.0, 0.0]

    def reference(t):
        """
        Reference forward position r(t) [m]. Starting at args.step_time it ramps
        linearly from 0 to args.step over args.ramp_time seconds (constant speed
        args.step / args.ramp_time), then holds. ramp_time = 0 gives a pure step.
        """
        if t < args.step_time:
            return 0.0
        if args.ramp_time <= 0.0:
            return args.step
        return args.step * min(1.0, (t - args.step_time) / args.ramp_time)

    logger = DataLogger(state_names=("x [m]", "theta [rad]", "x_dot [m/s]", "dtheta [rad/s]"),
                        output_names=("V [V]",))

    FALL_ANGLE = math.pi / 2.0     # rad, |theta| above this counts as fallen
    max_abs_theta = 0.0  # largest |theta| seen, to detect a fall

    # --- Main loop ---
    try:
        # --headless: no viewer, no real-time sleep, stops after T_PLOT
        viewer_ctx = (contextlib.nullcontext() if args.headless
                      else mujoco.viewer.launch_passive(model, data))
        with viewer_ctx as viewer:
            step = 0
            print_interval = 1  # in control ticks

            while args.headless or viewer.is_running():
                if (args.auto_close or args.headless) and data.time > T_PLOT:
                    break
                # Sample sensors and update the control only on control ticks.
                # (estimate_state advances the comp. filter and encoder finite
                # difference, so it must be called once per tick, not every step.)
                if step % N_CTRL == 0:
                    state = env.get_true_state()
                    max_abs_theta = max(max_abs_theta, abs(state[1]))
                    est_state = env.estimate_state()

                    # Plot the observer's x_hat (the estimate u is computed from) if there is one
                    if isinstance(controller, ObserverBasedController):
                        plotted_est = controller.x_hat.copy()
                    else:
                        plotted_est = est_state

                    # Control from the sensor estimate, or the true state with --true-state
                    feedback = state if args.true_state else est_state
                    r = reference(data.time)
                    u = controller.compute_control(feedback, r=r)

                    if data.time <= T_PLOT:
                        # Desired state (plotted units): x = r, everything else 0
                        logger.log(data.time, TO_LINEAR * state, u,
                                   est_state=TO_LINEAR * plotted_est,
                                   ref=np.array([r, theta_des, 0.0, 0.0]))

                    if abs(u) >= U_LIMIT and not args.headless:
                        print(f"Voltage saturated at {u:.2f} V")
                    env.apply_control(u)  # held until the next tick (ZOH)

                    if not args.headless and (step // N_CTRL) % print_interval == 0:
                        print(f"Time: {data.time:6.2f}  "
                              f"x: {WHEEL_RADIUS * state[0]:7.4f} "
                              f"Theta: {state[1]:7.3f} "
                              f"x_dot: {WHEEL_RADIUS * state[2]:7.4f} "
                              f"theta_dot: {state[3]:7.3f} "
                              f"V: {u:7.3f}")

                # Step physics ONCE
                apply_push(data.time)
                mujoco.mj_step(model, data)

                step += 1
                if not args.headless:
                    viewer.sync()
                    time.sleep(model.opt.timestep * 1)
    finally:
        if len(logger):
            metrics = logger.metrics()  # MSE against the logged reference
            logger.print_metrics(metrics)
            print(f"Max |theta| {max_abs_theta:.4f} rad"
                  + ("  FELL" if max_abs_theta > FALL_ANGLE else ""))
            if not args.no_plot:
                # Save plot, named by run time and mode, e.g. logs/run_20261207_170000_observer.png
                os.makedirs(logger.log_dir, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                plot_path = os.path.join(logger.log_dir, f"run_{stamp}_{run_tag}.png")
                spans = ([(args.push_time, args.push_time + args.push_duration,
                           f"push {args.push:g} N")] if args.push != 0.0 else None)
                logger.plot(path=plot_path, t_max=T_PLOT, ylims=PLOT_YLIMS, metrics=metrics,
                            spans=spans)