import numpy as np
from scipy.linalg import block_diag
from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise
from lighttrack_control.algorithms.tracking.tracked_point import TrackedPoint


def box_kalman_filter(initial_state, Q_std, R_std, dt=1.0/30.0):
    """
    Tracks a 2D rectangular object (e.g. a bounding box) whose state includes
    position, velocity, and dimensions.

    Parameters
    ----------
    initial_state : sequence of floats
        [x, vx, y, vy, w, h]
    Q_std : float
        Standard deviation to use for process noise covariance matrix
    R_std : float
        Standard deviation to use for measurement noise covariance matrix

    Returns
    -------
    kf : filterpy.kalman.KalmanFilter instance
    """
    kf = KalmanFilter(dim_x=8, dim_z=4) #z=4
    dt = dt #1.7   # time step 1.0

    # state mean and covariance
    kf.x = np.array([initial_state]).T
    kf.P = np.eye(kf.dim_x) * 500.

    # no control inputs
    kf.u = 0.

    # state transition matrix
    kf.F = np.array([
        [1, dt, 0,  0,  0,  0,  0,  0],
        [0, 1,  0,  0,  0,  0,  0,  0],
        [0, 0,  1, dt, 0,  0,  0,  0],
        [0, 0,  0, 1,  0,  0,  0,  0],
        [0, 0,  0, 0,  1, dt, 0,  0],
        [0, 0,  0, 0,  0, 1,  0,  0],
        [0, 0,  0, 0,  0, 0,  1, dt],
        [0, 0,  0, 0,  0, 0,  0, 1]
    ])

    # measurement matrix - maps from state space to observation space, so
    # shape is dim_z x dim_x. Set coefficients for x,y,w,h to 1.0.
    kf.H = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0]
    ])

    # measurement noise covariance
    kf.R = np.eye(kf.dim_z) * R_std**2
    #kf.R = np.eye(kf.dim_z) * (R_std / 2)**2

    # process noise covariance for x-vx or y-vy pairs
    q = Q_discrete_white_noise(dim=2, dt=dt, var=Q_std**2)
    #q = Q_discrete_white_noise(dim=2, dt=dt, var=(Q_std * 2)**2)

    # assume width and height are uncorrelated
    q_wh = np.diag([Q_std**2, Q_std**2])

    kf.Q = block_diag(q, q, q_wh, q_wh)

    # q_wh = np.diag([Q_std**2, Q_std**2])
    # kf.Q = block_diag(q, q, q_wh, q_wh)


    return kf


class TrackedBox(TrackedPoint):
    """Class for tracking a 2D rectangular object (e.g. a bounding box) whose
    state includes position, velocity, width and height. The box is centered
    on (x,y). Extends TrackedPoint."""

    def __init__(self, state, sigma_Q, sigma_R, dt=1.0/30.0):
        x, vx, y, vy, w, vw, h, vh = state
        TrackedPoint.__init__(self, [x, vx, y, vy, w, vw, h, vh],
                              sigma_Q, sigma_R, dt=dt)

        # (fix issue #2 while you're here)
        self.kf = box_kalman_filter(state, sigma_Q, sigma_R, dt=dt)

        self.w, self.h = w, h
        self.v_width, self.v_height = vw, vh

        self.base_Q_std = sigma_Q
        self.base_R_std = sigma_R

        # ---- NEW: persistent adaptive stds, start at base ----
        self.current_Q_std_pos  = sigma_Q
        self.current_Q_std_size = sigma_Q
        self.current_R_std_pos  = sigma_R
        self.current_R_std_size = sigma_R

        # cached matrices (rebuilt below and by update_dt / adjust_filter)
        self.q_pos  = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_pos ** 2)
        # self.q_size = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_size ** 2)
        self.q_size = np.diag([self.current_Q_std_size ** 2,
                       self.current_Q_std_size ** 2])

    def update_dt(self, dt):
        if dt <= 0:
            return

        self.kf.F = np.array([
            [1, dt, 0,  0,  0,  0,  0,  0],
            [0, 1,  0,  0,  0,  0,  0,  0],
            [0, 0,  1, dt,  0,  0,  0,  0],
            [0, 0,  0, 1,   0,  0,  0,  0],
            [0, 0,  0, 0,   1, dt,  0,  0],
            [0, 0,  0, 0,   0, 1,   0,  0],
            [0, 0,  0, 0,   0,  0,  1, dt],
            [0, 0,  0, 0,   0,  0,  0, 1]
        ])

        # ---- CHANGED: use current_*, not base_* ----
        # self.q_pos  = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_pos ** 2)
        # self.q_size = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_size ** 2)

        self.q_pos  = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_pos ** 2)
        # self.q_size = np.diag([self.current_Q_std_size ** 2,
        #                     self.current_Q_std_size ** 2])

        q_x = np.array([
            [self.current_Q_std_pos**2 * dt, 0],
            [0, self.current_Q_std_pos**2]
        ])
        
        self.q_size = np.diag([self.current_Q_std_size**2, self.current_Q_std_size**2])
        
        self.kf.Q = block_diag(self.q_pos, self.q_pos, self.q_size, self.q_size)
        # R is dt-independent and already persists (only adjust_filter writes it)
    
    def apply_egomotion_shift(self, dx, dy, dt):
        """
        Shifts the Kalman filter's spatial state by (dx, dy) pixel offset
        caused by camera rotation, preserving target velocity states.
        """
        # Conservative estimate from the shift's own magnitude:
        sigma_eps = 0.03 * np.hypot(dx, dy) + 1.5   # 3% + 1.5 px floor

        # kf.x indices: 0=x, 1=vx, 2=y, 3=vy, 4=w, 5=vw, 6=h, 7=vh
        self.kf.x[0, 0] += dx
        self.kf.x[2, 0] += dy
        
        # Zero out camera-induced velocity spikes
        # self.kf.x[1, 0] -= dx / dt   # remove ego-induced pixel velocity
        # self.kf.x[3, 0] -= dy / dt

        self.kf.P[0, 0] += sigma_eps ** 2
        self.kf.P[2, 2] += sigma_eps ** 2

    def adjust_filter(self, rmsd_position, rmsd_size,
                      position_thresholds, size_thresholds, dt=1.0):
        pos_lower, pos_upper   = position_thresholds
        size_lower, size_upper = size_thresholds

        # ---- CHANGED: compute new values from BASE (stateless per call),
        #      so consecutive "rmsd too big" frames don't compound. ----
        new_Q_std_pos  = self.base_Q_std
        new_R_std_pos  = self.base_R_std
        new_Q_std_size = self.base_Q_std
        new_R_std_size = self.base_R_std

        # if rmsd_position > pos_upper or rmsd_size > size_upper:
        #     new_R_std_pos = self.base_R_std * (rmsd_position / pos_upper)
        #     new_Q_std_pos = self.base_Q_std * (pos_upper / rmsd_position)
        # elif rmsd_position < pos_lower or rmsd_size < size_lower:
        #     # explicit reset to base when motion is calm
        #     new_R_std_pos = self.base_R_std
        #     new_Q_std_pos = self.base_Q_std

        # if rmsd_size > size_upper:
        #     new_R_std_size = self.base_R_std * (rmsd_size / size_upper)
        #     new_Q_std_size = self.base_Q_std * (size_upper / rmsd_size)
        # elif rmsd_size < size_lower:
        #     new_R_std_size = self.base_R_std
        #     new_Q_std_size = self.base_Q_std

        if rmsd_position > pos_upper:
            # High motion: increase process noise (Q) to track acceleration/direction changes
            new_Q_std_pos = self.base_Q_std * (rmsd_position / pos_upper)
            new_R_std_pos = self.base_R_std
        else:
            new_Q_std_pos = self.base_Q_std
            new_R_std_pos = self.base_R_std

        # --- Size Noise Adjustment ---
        if rmsd_size > size_upper:
            # Rapid scale changes: increase size process noise
            new_Q_std_size = self.base_Q_std * (rmsd_size / size_upper)
            new_R_std_size = self.base_R_std
        else:
            new_Q_std_size = self.base_Q_std
            new_R_std_size = self.base_R_std

        # ---- NEW: persist ----
        self.current_Q_std_pos  = new_Q_std_pos
        self.current_R_std_pos  = new_R_std_pos
        self.current_Q_std_size = new_Q_std_size
        self.current_R_std_size = new_R_std_size

        # self.q_pos  = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_pos ** 2)
        # self.q_size = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_size ** 2)

        self.q_pos  = Q_discrete_white_noise(dim=2, dt=dt, var=self.current_Q_std_pos ** 2)
        self.q_size = np.diag([self.current_Q_std_size ** 2,
                            self.current_Q_std_size ** 2])

        self.kf.Q = block_diag(self.q_pos, self.q_pos, self.q_size, self.q_size)
        self.kf.R = np.diag([
            self.current_R_std_pos  ** 2, self.current_R_std_pos  ** 2,
            self.current_R_std_size ** 2, self.current_R_std_size ** 2,
        ])

    def step(self, z, dt=None):
        """See docs for TrackedPoint.step()

        Parameters
        ----------
        z : sequence of floats
            Measurement vector (x, y, w, h)
        """
        TrackedPoint.step(self, z, dt=dt)
        self.w = z[2]
        self.h = z[3]

    def kw(self):
        return self.kf.x[4, 0]

    def kvw(self):
        return self.kf.x[5, 0]

    def kh(self):
        return self.kf.x[6, 0]

    def kvh(self):
        return self.kf.x[7, 0]
    
    def coords(self):
        return (self.kx(), self.ky(), self.kw(), self.kh())
    def k_coords(self):
        return (int(self.kx()), int(self.ky()), int(self.kw()), int(self.kh()))

    def k_coords_float(self):
        return (self.kx(), self.ky(), self.kw(), self.kh())
    
    def k_speed(self):
        return(self.kvx(), self.kvy(), self.kvw(), self.kvh()) #remove /2 later

    def top_left(self):
        """NOTE: assumes y increases downwards according to image or SVG
        conventions. Coords are rounded to ints"""
        return (int(self.kx() - self.kw()/2), int(self.ky() - self.kh()/2))


    def bottom_right(self):
        """NOTE: assumes y increases downwards according to image or SVG
        conventions. Coords are rounded to ints"""
        return (int(self.kx() + self.kw()/2),
                int(self.ky() + self.kh()/2))

    def k_top_left(self):
        """NOTE: assumes y increases downwards according to image or SVG
        conventions. Coords are rounded to ints"""
        return (int(self.kx() - self.kw()/2),
                int(self.ky() - self.kh()/2))

    def k_bottom_right(self):
        """NOTE: assumes y increases downwards according to image or SVG
        conventions. Coords are rounded to ints"""
        return (int(self.kx() + self.kw()/2),
                int(self.ky() + self.kh()/2))