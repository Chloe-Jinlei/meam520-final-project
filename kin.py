import numpy as np
from math import pi, sin, cos

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False

    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap

LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
CENTER = 0.5 * (LOWER + UPPER)
RANGE = UPPER - LOWER
VMAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])
MARGIN = 0.05

DH_A = np.array([0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0])
DH_ALPHA = np.array([-pi / 2, pi / 2, pi / 2, -pi / 2, pi / 2, pi / 2, 0.0])
DH_D = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.210])
DH_OFF = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -pi / 4])


@njit(cache=True, nogil=True)
def fkjac(q):
    T = np.eye(4)
    org = np.zeros((8, 3))
    axs = np.zeros((7, 3))
    for i in range(7):
        axs[i, 0] = T[0, 2]
        axs[i, 1] = T[1, 2]
        axs[i, 2] = T[2, 2]
        th = q[i] + DH_OFF[i]
        ct = np.cos(th)
        st = np.sin(th)
        ca = np.cos(DH_ALPHA[i])
        sa = np.sin(DH_ALPHA[i])
        A = np.zeros((4, 4))
        A[0, 0] = ct
        A[0, 1] = -st * ca
        A[0, 2] = st * sa
        A[0, 3] = DH_A[i] * ct
        A[1, 0] = st
        A[1, 1] = ct * ca
        A[1, 2] = -ct * sa
        A[1, 3] = DH_A[i] * st
        A[2, 1] = sa
        A[2, 2] = ca
        A[2, 3] = DH_D[i]
        A[3, 3] = 1.0
        T = T @ A
        org[i + 1, 0] = T[0, 3]
        org[i + 1, 1] = T[1, 3]
        org[i + 1, 2] = T[2, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        rx = org[7, 0] - org[i, 0]
        ry = org[7, 1] - org[i, 1]
        rz = org[7, 2] - org[i, 2]
        J[0, i] = axs[i, 1] * rz - axs[i, 2] * ry
        J[1, i] = axs[i, 2] * rx - axs[i, 0] * rz
        J[2, i] = axs[i, 0] * ry - axs[i, 1] * rx
        J[3, i] = axs[i, 0]
        J[4, i] = axs[i, 1]
        J[5, i] = axs[i, 2]
    return T, J


@njit(cache=True, nogil=True)
def rot_err(Rt, Rc):
    Re = Rt @ Rc.T
    w = np.zeros(3)
    w[0] = 0.5 * (Re[2, 1] - Re[1, 2])
    w[1] = 0.5 * (Re[0, 2] - Re[2, 0])
    w[2] = 0.5 * (Re[1, 0] - Re[0, 1])
    s = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    c = 0.5 * (Re[0, 0] + Re[1, 1] + Re[2, 2] - 1.0)
    ang = np.arctan2(s, c)
    if s < 1e-9:
        if c > 0:
            return np.zeros(3)
        k = 0
        if Re[1, 1] > Re[0, 0]:
            k = 1
        if Re[2, 2] > Re[k, k]:
            k = 2
        ax = np.zeros(3)
        den = np.sqrt(max((Re[k, k] + 1.0) / 2.0, 1e-12))
        for i in range(3):
            ax[i] = (Re[i, k] + (1.0 if i == k else 0.0)) / 2.0 / den
        return ang * ax
    return w / s * ang


@njit(cache=True, nogil=True)
def ik_core(T, seed, max_iter, tol_p, tol_r, post, gain, lam, lo, hi):
    q = np.minimum(np.maximum(seed, lo), hi)
    eye6 = np.eye(6)
    eye7 = np.eye(7)
    for it in range(max_iter):
        Tc, J = fkjac(q)
        dp = T[:3, 3] - Tc[:3, 3]
        w = rot_err(np.ascontiguousarray(T[:3, :3]), np.ascontiguousarray(Tc[:3, :3]))
        np_ = np.sqrt(dp[0] ** 2 + dp[1] ** 2 + dp[2] ** 2)
        nw = np.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2)
        if np_ < tol_p and nw < tol_r:
            return True, q
        e = np.zeros(6)
        e[:3] = dp
        e[3:] = w
        n = np.sqrt(np_ * np_ + nw * nw)
        if n > 0.5:
            e = e * 0.5 / n
        JJt = J @ J.T + lam * lam * eye6
        Jp = J.T @ np.linalg.inv(JJt)
        dq = Jp @ e
        dq0 = gain * (post - q) / (hi - lo) * 0.3
        dq = dq + (eye7 - Jp @ J) @ dq0
        m = np.max(np.abs(dq))
        if m > 0.3:
            dq = dq * 0.3 / m
        q = np.minimum(np.maximum(q + dq, lo), hi)
    return False, q


_LO = LOWER + MARGIN
_HI = UPPER - MARGIN


def fk_T(q):
    return fkjac(np.asarray(q, dtype=np.float64))[0]


def jac(q):
    return fkjac(np.asarray(q, dtype=np.float64))[1]


def ik(T, seed, max_iter=120, tol_p=2e-4, tol_r=2e-3, center_gain=0.3, posture=None, lam=0.02):
    post = CENTER if posture is None else np.asarray(posture, dtype=np.float64)
    ok, q = ik_core(np.ascontiguousarray(T, dtype=np.float64), np.asarray(seed, dtype=np.float64).copy(), max_iter, tol_p, tol_r, post, center_gain, lam, _LO, _HI)
    return q if ok else None


def ik_multi(T, seeds, **kw):
    for s in seeds:
        q = ik(T, s, **kw)
        if q is not None:
            return q
    return None


def rotz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def roty(a):
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


def rotx(a):
    return np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])


DOWN = np.diag([1.0, -1.0, -1.0])


def pose(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def limit_margin(q):
    return float(np.min(np.minimum(q - LOWER, UPPER - q)))


def warmup():
    q = CENTER.copy()
    T = fk_T(q)
    ik(T, q + 0.1)
