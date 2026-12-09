from collections import deque
import numpy as np
from numpy.linalg import norm, eig

from filterpy.kalman import KalmanFilter
from filterpy.common import Q_discrete_white_noise

from scipy.linalg import block_diag


def point_2d_kalman_filter(initial_state, Q_std, R_std, dt=1.0/30.0):
    kf = KalmanFilter(dim_x=8, dim_z=4)

    kf.x = np.array([initial_state]).T
    kf.P = np.eye(kf.dim_x) * 500.
    kf.u = 0.

    kf.F = np.array([[1, dt, 0,  0,  0,  0,  0,  0],
                     [0, 1,  0,  0,  0,  0,  0,  0],
                     [0, 0,  1, dt,  0,  0,  0,  0],
                     [0, 0,  0, 1,   0,  0,  0,  0],
                     [0, 0,  0, 0,   1, dt,  0,  0],
                     [0, 0,  0, 0,   0, 1,   0,  0],
                     [0, 0,  0, 0,   0,  0,  1, dt],
                     [0, 0,  0, 0,   0,  0,  0, 1]])

    kf.H = np.array([[1, 0, 0, 0, 0, 0, 0, 0],
                     [0, 0, 1, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 1, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0, 1, 0]])

    kf.R = np.eye(kf.dim_z) * R_std**2

    q = Q_discrete_white_noise(dim=2, dt=dt, var=Q_std**2)
    kf.Q = block_diag(q, q, q, q)

    return kf

def match_tracks_to_observations(tracked_objects,
                                 observations,
                                 track_adder,
                                 distance_threshold=100, #30
                                 max_n_coasts=30,
                                 min_lifetime=3,
                                 dt=1.0/30.0):
    """Associate tracks to observations. The `tracked_objects` and
    `observations` lists are modified in-place.

    Parameters
    ----------
    tracked_objects : list
        list of TrackedPoint instances
    observations : sequence of int or float pairs
        list of observed (x,y) positions
    track_adder : function
        Callback that appends a track to the tracked_objects list
    distance_threshold : int
        Maximum distance to nearest observation for matching
    max_n_coasts : int, optional, default=3
        Max number of time steps the track can propagate without an observation
        (prediction-only) before being removed
    min_lifetime : int, optional, default=3
        Minimum number of steps this track has taken to be considered worth
        saving to the returned array.

    Returns
    -------
    finished_tracks : list of TrackedPoints
        Good tracks that have run their course
    """
    finished_tracks = []

    # Advance each tracker to the nearest available measurement.
    # If no nearby measurement is found in this frame, coast.
    for track in tracked_objects:
        nearest_observation, distance = track.nearest_observation(observations)
        if distance < distance_threshold:
            track.step(nearest_observation, dt=dt)
            observations.remove(nearest_observation)
            track.n_coasts = 0
        else:
            track.coast(dt=dt)

    # Handle lost or out-of-bounds tracks. If the track is disappearing
    # after a good run, transfer it to the `finished_tracks` list.
    for t in tracked_objects:
        if t.is_valid():
            pass
        else:
            if t.lifetime > min_lifetime and t.n_coasts < t.max_n_coasts:
                finished_tracks.append(t)
            tracked_objects.remove(t)

    # Start tracking any remaining measurements under the assumption
    # that they are new (not yet tracked).
    for observation in observations:
        track_adder(tracked_objects, observation, dt=dt)

    # Clear the array of observations for the next time step.
    observations[:] = []
    return finished_tracks


class Bounds2D(object):
    def __init__(self, xmin, ymin, xmax, ymax):
        self.xmin = xmin
        self.ymin = ymin
        self.xmax = xmax
        self.ymax = ymax

    def contains(self, x, y):
        return (self.xmin <= x < self.xmax and self.ymin <= y < self.ymax)


class TrackedPoint(object):
    def __init__(self, state, sigma_Q, sigma_R, dt=1.0/30.0):
        """
        Parameters
        ----------
        state : sequence of floats
            [x, vx, y, vy]
        sigma_Q : float
            Process noise sigma parameter
        sigma_R : float
            Measurement noise sigma parameter
        """
        x, vx, y, vy, w, vw, h, vh = state
        self.id = 0
        self.vx = vx
        self.vy = vy
        self.v_width = vw
        self.v_height = vh
        self.boundary = Bounds2D(0, 0, 1000, 1000)
        self.lifetime = 0
        self.n_tail_points = 50
        self.n_coasts = 0
        self.max_n_coasts = 15
        self.coast_length = 0.
        self.max_coast_length = 1000.
        
        # Store parameters for dynamic Q/R updates
        self.sigma_Q = sigma_Q
        self.sigma_R = sigma_R
        
        self.kf = point_2d_kalman_filter([x, vx, y, vy, w, vw, h, vh], sigma_Q, sigma_R, dt=dt)
        self.obs_tail = deque()
        self.kf_tail = deque()

    def update_dt(self, dt):
        """Update F and Q matrices inside the Kalman filter using frame delta time."""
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

        q = Q_discrete_white_noise(dim=2, dt=dt, var=self.sigma_Q**2)
        self.kf.Q = block_diag(q, q, q, q)

    def step(self, z, dt=None):
        """Advance tracker given observation vector `z`. Do a predict-correct
        cycle and update internal state. The first two entries of `z` MUST be
        the 2D position x, y.

        Parameters
        ----------
        z: sequence of floats
            Measurement vector (x, y, ...)
        """
        if dt is not None:
            self.update_dt(dt)
        self.lifetime += 1

        x, y, w, h = z[0], z[1], z[2], z[3]

        self.obs_tail.append((x, y, w, h))

        if len(self.obs_tail) > self.n_tail_points:
            self.obs_tail.popleft()

        if not self.boundary.contains(x, y):
            return
        else:
            self.kf.predict()
            self.kf.update(np.asarray(z).reshape([len(z), 1]))
            self._raw_x, self._raw_y = z[0], z[1]
        self.update_tail()

    def coast(self, dt=None):
        if dt is not None:
            self.update_dt(dt)

        self.kf.predict()
        self.update_tail()
        next_pos = np.array((self.kx() + self.kvx(), self.ky() + self.kvy()))
        next_size = np.array((self.kw() + self.kvw(), self.kh() + self.kvh()))
        self.coast_length += norm(next_pos - np.array((self.kx(), self.ky())))
        self.n_coasts += 1
        self.lifetime += 1

    def nearest_observation(self, z_candidates):
        nearest = None
        here = np.array((self.kx(), self.ky()))
        min_dist = np.inf

        # TODO vectorize
        for i, point in enumerate(z_candidates):
            dist = norm(np.array(point)[0:2] - here)
            if dist < min_dist:
                min_dist = dist
                nearest = point
        return nearest, min_dist

    def update_tail(self):
        self.kf_tail.append((self.kx(), self.ky(), self.kw(), self.kh()))
        if len(self.kf_tail) > self.n_tail_points:
            self.kf_tail.popleft()

    def kx(self):
        return self.kf.x[0, 0]

    def kvx(self):
        return self.kf.x[1, 0]

    def ky(self):
        return self.kf.x[2, 0]

    def kvy(self):
        return self.kf.x[3, 0]

    def kw(self):
        return self.kf.x[4, 0]

    def kvw(self):
        return self.kf.x[5, 0]

    def kh(self):
        return self.kf.x[6, 0]

    def kvh(self):
        return self.kf.x[7, 0]

    def in_bounds(self):
        return self.boundary.contains(self.kx(), self.ky())

    def coasted_too_long(self):
        return self.n_coasts > self.max_n_coasts

    def coasted_too_far(self):
        return self.coast_length > self.max_coast_length

    def is_valid(self):
        if not self.in_bounds():
            return False
        if self.coasted_too_long():
            return False
        if self.coasted_too_far():
            return False
        return True

    def covariance_ellipse(self):
        """Return center position, 1-sigma axes, and orientation of uncertainty
        ellipse from the x and y components of the state covariance matrix

        Parameters
        ----------
        None

        Returns
        -------
        x, y : float
            center of ellipse
        a, b : float
            semimajor and semiminor axis lengths (1 sigma)
        phi : float
            angle of semimajor axis w.r.t. the x axis in radians
        """
        P = self.kf.P[0:4:2, 0:4:2]  # x-y covariance matrix
        lambdas, vs = eig(P)
        a, b = np.sqrt(lambdas)  # semimajor and semiminor axes
        phi = np.arctan2(vs[1], vs[0])[0]  # ellipse rotation angle
        x, y = self.kx(), self.ky()  # center point
        return x, y, a, b, phi