import mujoco
import mujoco.viewer
import time
import numpy as np
from data_logger_copy import DataLogger
from scipy.linalg import solve_discrete_are

# Encoder resolution
TICKS_PER_REV = 1024
WHEEL_RADIUS = 0.075   # 7.5 cm diameter wheel


class PyClopsEnv():
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path("./balancing_bot/scene.xml")
        self.data = mujoco.MjData(self.model)

        # Previous encoder state for velocity estimation
        self.prev_right_pos = 0.0
        self.prev_left_pos = 0.0
        self.prev_time = 0.0

        self.prev_pitch = 0.0

        # Complementary filter state for pitch
        self.pitch_estimate = 0.0
        self.alpha = 0.98  # gyro trust factor (0.95-0.99 typical)

    def get_imu(self):
        """Read simulated IMU data from MuJoCo sensors."""
        accel = self.data.sensor("imu_accel").data.copy()
        gyro = self.data.sensor("imu_gyro").data.copy()
        return accel, gyro

    def get_encoders(self):
        """Read simulated wheel encoders (position only) and derive velocity."""
        right_pos = self.data.sensor("right_wheel_pos").data[0]
        left_pos = self.data.sensor("left_wheel_pos").data[0]
        t = self.data.time

        # Derive velocity via finite difference
        dt = t - self.prev_time
        if dt > 0:
            right_vel = (right_pos - self.prev_right_pos) / dt
            left_vel = (left_pos - self.prev_left_pos) / dt
        else:
            right_vel = 0.0
            left_vel = 0.0

        # Update previous state
        self.prev_right_pos = right_pos
        self.prev_left_pos = left_pos
        self.prev_time = t

        return right_pos, left_pos, right_vel, left_vel

    def estimate_pitch(self, accel, gyro, dt):
        """Get pitch angle directly from qpos (freejoint quaternion)."""
        # Freejoint qpos: [x, y, z, qw, qx, qy, qz]
        quat = self.data.qpos[3:7]  # [w, x, y, z]
        w, x, y, z = quat
 
        # Extract pitch (rotation about x-axis) from quaternion
        pitch = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
 
        # Pitch rate via finite difference
        dt = self.model.opt.timestep
        # pitch_rate = (pitch - self.prev_pitch) / dt if dt > 0 else 0.0
        pitch_rate = self.data.qvel[3]
        self.prev_pitch = pitch
 
        return pitch, pitch_rate

    def estimate_state(self):
        """Build state vector [x, theta, x_dot, theta_dot] from sensors."""
        accel, gyro = self.get_imu()
        right_pos, left_pos, right_vel, left_vel = self.get_encoders()

        dt = self.model.opt.timestep

        # Forward position & velocity (average of both wheels)
        # x = WHEEL_RADIUS * (right_pos + left_pos) / 2.0
        # dx = WHEEL_RADIUS * (right_vel + left_vel) / 2.0

        x = self.data.qpos[1]
        dx = self.data.qvel[1]

        theta, dtheta = self.estimate_pitch(accel, gyro, dt)

        return np.array([x, theta, dx, dtheta])

    def lqr_control(self, state, x_des, K):
        """Compute control input: u = -K @ (state - x_des)"""
        error = state - x_des
        u = -K @ error
        return u
    
class LQRController:
    def __init__(self, env):
        self.env = env
        self.nu = env.model.nu # Number of Actuated DOFs (2)
        self.nv = env.model.nv # Total DOFs (8) SE(3) + 2 wheels

        self.A, self.B = self.linearize_dynamics()
        self.K = self.compute_lqr_gain(Q=np.diag([20, 100, 10, 100]), R=np.diag([1, 1]))
        print("LQR Gain K:\n", self.K)

    def linearize_dynamics(self):
        # Allocate Jacobians
        # A is (2*nv x 2*nv), B is (2*nv x nu)
        A_full = np.zeros((2 * self.nv, 2 * self.nv))
        B_full = np.zeros((2 * self.nv, self.nu))

        eps = 1e-6
        flg_centered = 1
 
        mujoco.mjd_transitionFD(self.env.model, self.env.data, eps, flg_centered, A_full, B_full, None, None)


        # Index mapping for our 4-state LQR
        # In the 2*nv state vector: first nv entries = position, next nv = velocity
        idx_x = 0          # forward position (dof 0)
        idx_theta = 4      # pitch angle (dof 4, rotation about -axis)
        idx_x_dot = self.nv + 0
        idx_theta_dot = self.nv + 4
    
        state_idx = [idx_x, idx_theta, idx_x_dot, idx_theta_dot]

            # Extract the 4x4 and 4x2 sub-matrices
        A = A_full[np.ix_(state_idx, state_idx)]
        B = B_full[np.ix_(state_idx, range(self.nu))]

        return A, B
    
    def compute_lqr_gain(self, Q, R):
        """Solve the continuous-time Algebraic Riccati Equation for LQR gain."""
        P = solve_discrete_are(self.A, self.B, Q, R)
        self.K = np.linalg.inv(R + self.B.T @ P @ self.B) @ (self.B.T @ P @ self.A)

        return self.K
    
    def compute_control(self, state, x_des, K):
        error = state - x_des
        u = -K @ error
        return u

class PIDController:
    def __init__(self, kp, ki, kd, limit=5.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.limit = limit
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, error, dt, measurement_rate=None):
        if dt <= 0:
            return 0.0

        if measurement_rate is not None:
            derivative = -measurement_rate
        else:
            derivative = (error - self.prev_error) /dt

        self.prev_error = error

        output = (self.kp * error + self.ki * self.integral + self.kd * derivative)

        if self.ki != 0:
            proposed_integral = self.integral + error * dt
            proposed_output = (self.kp * error + self.ki * proposed_integral+ self.kd * derivative)
            if abs(proposed_output) < self.limit:
                self.integral = proposed_integral

        return np.clip(output, -self.limit, self.limit)
 
if __name__ == "__main__":
    env = PyClopsEnv()
    model = env.model
    data = env.data
    x_des = np.array([0.0, 0.0, 0.0, 0.0])
    K = np.array([1.4142, -2.2646, 2.5880, -1.2551])
    U_LIMIT = 12.6
    
    #change this to get a step input
    STEP_TEST = True
    STEP_TIME = 2.0
    STEP_SIZE = 0.5
    
    position_controller = PIDController(kp = 0.5, ki = 0.05, kd = 0.5, limit = 0.15)
    pitch_controller = PIDController(kp = 20.0, ki = 5.0, kd = 2.0, limit = 1.89)

    theta_des = 0.0
    logger = DataLogger(state_names=("x [m]", "theta [rad]", "x_dot [m/s]", "dtheta [rad/s]"), output_names=("V [V]",))    
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            step = 0
            print_interval = int(0.1 / model.opt.timestep)
            
            viewer.cam.azimuth = 0
            viewer.cam.elevation = -10
            viewer.cam.distance = 2.0
            viewer.cam.lookat[:] = [0, 0, 0.3]

            while viewer.is_running():
                # Read sensors and compute control
                state = env.estimate_state()
                est_state = state.copy()
                if STEP_TEST:
                    if data.time >= STEP_TIME:
                        x_des[0] = STEP_SIZE
                        
                    else:
                        x_des[0]= 0.0
            
                position_error = x_des[0]-state[0]
                                
                theta_des = -position_controller.compute(position_error, model.opt.timestep, measurement_rate=state[2])
                pitch_error = theta_des - state[1]
                tau = pitch_controller.compute(pitch_error, model.opt.timestep, measurement_rate=state[3])
                
                '''voltage conversion stuff, assuming both wheels experience same thing since tau is the same'''
                joint_id = model.joint("right_wheel").id
                wheel_dof = model.jnt_dofadr[joint_id]
                wheel_velocity = data.qvel[wheel_dof]
                voltage = (-tau + 0.045 * wheel_velocity) / 0.15

                voltage = np.clip(voltage, -12.6, 12.6)

                data.ctrl[0] = voltage
                data.ctrl[1] = -voltage

                desired_state = np.array([x_des[0], 0.0, 0.0, 0.0])
                logger.log(data.time, state, voltage, est_state = est_state, des_state = desired_state)

                if step % print_interval == 0:
                    print(f"Time: {data.time:6.2f}  "
                        f"x [m]: {state[0]:7.3f} "
                        f"theta [rad]: {state[1]:7.3f} "
                        f"x_dot [m/s]: {state[2]:7.3f} "
                        f"theta_dot [rad/s]: {state[3]:7.3f} ")
                        # f"right_voltage: {right_voltage:7.3f} "
                        # f"left_voltage: {left_voltage:7.3f} ")                        
                        #f"U: {u[0]:7.3f} {u[1]:7.3f}")

                # Step physics ONCE
                mujoco.mj_step(model, data)

                step += 1
                viewer.sync()
                time.sleep(model.opt.timestep)
        print("Number of logged data points:", len(logger))
    finally:
        if len(logger):
            metrics = logger.metrics()
            logger.print_metrics(metrics)
            logger.plot(metrics=metrics)
