import os
import threading
import numpy as np
import rospy
from math import pi, sin, cos, atan2
from scipy.interpolate import CubicSpline
from core.utils import time_in_seconds as now
from kin import (fk_T, ik, ik_multi, pose, rotz, LOWER, UPPER, VMAX, limit_margin)

Z = np.array([0.0, 0.0, 1.0])
VCAP = np.array([1.2, 1.2, 1.2, 1.2, 1.0, 0.8, 0.55])


def log(*a):
    print("[%7.2f]" % (now() - log.t0), *a, flush=True)


log.t0 = 0.0


class ReleaseError(RuntimeError):
    """Opening was not confirmed; leave the arm at the placement pose."""


class Traj:
    def __init__(self, times, Q, v0=None, v1=None):
        Q = np.array(Q, float)
        v0 = np.zeros(7) if v0 is None else v0
        v1 = np.zeros(7) if v1 is None else v1
        self.cs = CubicSpline(np.array(times, float), Q, axis=0, bc_type=((1, v0), (1, v1)))
        self.t0 = times[0]
        self.t1 = times[-1]
        self.qe = Q[-1].copy()
        self.v1 = v1

    def eval(self, t):
        if t <= self.t0:
            return self.cs(self.t0), self.cs(self.t0, 1)
        if t >= self.t1:
            return self.qe + self.v1 * min(t - self.t1, 0.2), self.v1 if t - self.t1 < 0.2 else np.zeros(7)
        return self.cs(t), self.cs(t, 1)


AVG_FRAC = [None]
MOVE = [os.environ.get("MOVE", "position")]
TOUCH = [os.environ.get("TOUCH", "grasp")]
SPEED_RATIO = 0.15
TOUCH_RATIO = 0.05
MIN_DUR = 0.5
RECT_AXIS = [0]
RECT_IDS = set()
PAIR_RECT = [False]
SPLIT_TEST = [False]


def block_id(name):
    digits = "".join(ch for ch in name.split('_')[0] if ch.isdigit())
    return int(digits) if digits else -1


def is_rect(name):
    return name.startswith('rect') or block_id(name) in RECT_IDS


def merge_pairs(dets, halves):
    names = [n for n in dets if not n.startswith('rect')]
    used = set()
    out = dict(dets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a in used or b in used or ('dynamic' in a) != ('dynamic' in b):
                continue
            pa, pb = dets[a][:3, 3], dets[b][:3, 3]
            if 0.040 < np.linalg.norm(pa[:2] - pb[:2]) < 0.062 and abs(pa[2] - pb[2]) < 0.02:
                used.update((a, b))
                halves.update((a, b))
                la = np.array([pb[0] - pa[0], pb[1] - pa[1], 0.0])
                la /= np.linalg.norm(la)
                T = np.eye(4)
                T[:3, 0] = la
                T[:3, 1] = np.cross(Z, la)
                T[:3, 2] = Z
                T[:3, 3] = 0.5 * (pa + pb)
                lo, hi = sorted((block_id(a), block_id(b)))
                out.pop(a, None)
                out.pop(b, None)
                out["rect%dx%d_%s" % (lo, hi, 'dynamic' if 'dynamic' in a else 'static')] = T
    for n in list(out):
        if n in halves:
            out.pop(n)
    return out


def time_path(Q, vfrac, alim, t_start, v0=None, tmin=0.12):
    Q = np.array(Q, float)
    if AVG_FRAC[0] is not None:
        vfrac = min(vfrac, 1.6 * AVG_FRAC[0])
    vlim = np.minimum(vfrac * VMAX, VCAP)
    dts = []
    floors = []
    for a, b in zip(Q[:-1], Q[1:]):
        d = np.abs(b - a)
        fl = float(np.max(d / (AVG_FRAC[0] * VMAX))) if AVG_FRAC[0] is not None else 0.0
        floors.append(fl)
        dts.append(max(float(np.max(d / vlim)) * 1.3, float(np.sqrt(np.max(d) / alim)) * 1.6, tmin, fl))
    dts = np.array(dts)
    floors = np.array(floors)
    for _ in range(6):
        times = t_start + np.concatenate([[0.0], np.cumsum(dts)])
        tr = Traj(times, Q, v0=v0)
        ts = np.linspace(times[0], times[-1], 60 * len(dts) + 1)
        v = np.abs(tr.cs(ts, 1)) / vlim
        a = np.abs(tr.cs(ts, 2)) / alim
        s = max(float(v.max()), float(np.sqrt(a.max())))
        if 0.92 <= s <= 1.0:
            break
        new = np.maximum(dts * max(s, 0.5) * 1.02, floors)
        if np.allclose(new, dts):
            break
        dts = new
    times = t_start + np.concatenate([[0.0], np.cumsum(dts)])
    return Traj(times, Q, v0=v0)


class Robot:
    def __init__(self, arm, detector, hz=125.0, vfrac=0.7, alim=6.0, sim=True):
        self.sim = sim
        self.arm = arm
        self.detector = detector
        self.hz = hz
        self.vfrac = vfrac
        self.alim = alim
        self.lock = threading.Lock()
        q = np.array(arm.get_positions())
        self.traj = Traj([now(), now() + 0.05], [q, q])
        self.running = False
        self.max_err = 0.0
        self.H_ee_cam = detector.get_H_ee_camera()
        self.grip_thread = None
        self.busy_until = 0.0
        self.fast_n = 0
        self.seg_err = 0.0
        self.grip_busy = float(os.environ.get("GRIP_BUSY", "5.0" if sim else "0.4"))
        self.release_wait = 5.0 if sim else 2.0
        # This robot reports 0.0450-0.0451 m after a confirmed physical release.
        self.release_open_width = 0.040
        self.grip_result = None
        self.grip_error = None
        self.grip_cmd = None
        self.held_offset = None
        log("gripper control: open_gripper() / close_gripper()")
        log("release control: synchronous open; hardware opening threshold %.4f m before retreat" % self.release_open_width)
        self.hold_ki = float(os.environ.get("HOLD_KI", "0"))
        self.bias = np.zeros(7)
        self.halves = set()
        self.err_hold = 0.0
        self.pos = MOVE[0] != "stream"
        self.over = float(os.environ.get("MOVE_OVER", "0.75"))
        self.touch_over = float(os.environ.get("TOUCH_OVER", "-0.2" if sim else "0.6"))
        self.moves = 0
        self.move_time = 0.0
        self.touches = 0

    def uses_touch(self, kind):
        return self.pos and TOUCH[0] in ("all", kind)

    def touch_time(self, qa, qb):
        d = np.abs(np.array(qb, float) - np.array(qa, float))
        return max(float(np.max(d / VMAX)), MIN_DUR) / TOUCH_RATIO + self.touch_over

    def desc_time(self, qa, qb, kind="grasp"):
        return self.touch_time(qa, qb) if self.uses_touch(kind) else self.pos_time(qa, qb)

    def traj_time(self, qa, qb, kind="grasp"):
        d = np.abs(np.array(qb, float) - np.array(qa, float))
        return max(float(np.max(d / VMAX)), MIN_DUR) / (TOUCH_RATIO if self.uses_touch(kind) else SPEED_RATIO)

    def desc_nominal(self, kind="grasp"):
        return (MIN_DUR / TOUCH_RATIO + self.touch_over) if self.uses_touch(kind) else (MIN_DUR / SPEED_RATIO + self.over)

    def pos_time(self, qa, qb):
        d = np.abs(np.array(qb, float) - np.array(qa, float))
        return max(float(np.max(d / VMAX)), MIN_DUR) / SPEED_RATIO + self.over

    def path_time(self, Q, v0=None):
        if self.pos:
            return sum(self.pos_time(a, b) for a, b in zip(Q[:-1], Q[1:]) if np.abs(np.array(b, float) - np.array(a, float)).max() > 0.002)
        return time_path(Q, self.vfrac, self.alim, 0.0, v0=v0).t1

    def move_blocking(self, q_target, touch=False):
        q_target = np.array(q_target, float)
        q0 = self.q()
        if np.abs(q_target - q0).max() <= 0.002:
            return False
        t0 = now()
        hit = False
        if touch:
            est = self.touch_time(q0, q_target) - self.touch_over
            try:
                hit = bool(self.arm.safe_move_to_touch(q_target, timeout=est + 2.0))
            except TypeError:
                hit = bool(self.arm.safe_move_to_touch(q_target))
            self.touches += 1
        else:
            est = self.pos_time(q0, q_target) - self.over
            self.arm.safe_move_to_position(q_target)
        took = now() - t0
        e = float(np.abs(self.q() - q_target).max())
        self.moves += 1
        self.move_time += took
        if e < 0.01 and not hit:
            if touch:
                self.touch_over = float(np.clip(0.6 * self.touch_over + 0.4 * (took - est), -1.5, 2.5))
            else:
                self.over = float(np.clip(0.7 * self.over + 0.3 * (took - est), 0.3, 2.0))
        if e > self.max_err:
            self.max_err = e
        if e > self.seg_err:
            self.seg_err = e
        if e > 0.01 and not touch:
            log("  move stopped %.3f rad short of its target" % e)
            hit = True
        return hit

    def start(self):
        if self.pos:
            return
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def stop(self):
        self.running = False

    def reset_err(self):
        e = self.seg_err
        self.seg_err = 0.0
        return e

    def _loop(self):
        rate = rospy.Rate(self.hz)
        while self.running and not rospy.is_shutdown():
            t = now()
            with self.lock:
                tr = self.traj
            q, v = tr.eval(t)
            try:
                vm = np.array(self.arm.get_velocities())
                vd = float(np.linalg.norm(v - vm))
                if vd > 1.6:
                    self.fast_n += 1
                    if self.fast_n % 40 == 1:
                        log("VEL diff %.2f cmd %s meas %s" % (vd, np.round(v, 2).tolist(), np.round(vm, 2).tolist()))
                qm = np.array(self.arm.get_positions())
                holding = t > tr.t1 + 0.25 and float(np.abs(v).max()) < 1e-6
                if holding:
                    self.err_hold = 0.9 * self.err_hold + 0.1 * float(np.abs(qm - q).max())
                    if self.hold_ki > 0:
                        self.bias = np.clip(self.bias + self.hold_ki / self.hz * (q - qm), -0.04, 0.04)
                self.arm.safe_set_joint_positions_velocities(q + self.bias, v)
                e = float(np.abs(qm - q).max())
                if e > self.max_err:
                    self.max_err = e
                if e > self.seg_err:
                    self.seg_err = e
            except Exception as ex:
                print("stream error", ex)
            rate.sleep()

    def ref(self, t=None):
        if self.pos:
            return self.q(), np.zeros(7)
        with self.lock:
            return self.traj.eval(now() if t is None else t)

    def q(self):
        return np.array(self.arm.get_positions())

    def set_traj(self, tr):
        with self.lock:
            self.traj = tr

    def go(self, waypoints, vfrac=None, alim=None, wait=True, settle=0.08, tol=0.01):
        if self.pos:
            t0 = now()
            n0 = self.moves
            est = self.path_time([self.q()] + [np.array(w, float) for w in waypoints])
            for w in waypoints:
                self.move_blocking(w)
            q_end = np.array(waypoints[-1], float)
            if self.moves > n0:
                log("  move %d wp expected %.2f s, took %.2f s, end err %.4f" % (self.moves - n0, est, now() - t0, self.reset_err()))
            return Traj([t0, t0 + max(est, 0.05)], [q_end, q_end])
        qr, vr = self.ref()
        t0 = now()
        tr = time_path([qr] + [np.array(w, float) for w in waypoints], vfrac or self.vfrac, alim or self.alim, t0, v0=vr)
        self.set_traj(tr)
        if wait:
            self.wait_traj(tr, settle, tol)
            log("  move %d wp planned %.2f s, took %.2f s, max err %.3f" % (len(waypoints), tr.t1 - t0, now() - t0, self.reset_err()))
        return tr

    def go_timed(self, times, waypoints, v1=None, wait=False):
        qr, vr = self.ref()
        t0 = now()
        tr = Traj([t0] + list(times), [qr] + [np.array(w, float) for w in waypoints], v0=vr, v1=v1)
        self.set_traj(tr)
        if wait:
            self.wait_traj(tr, 0.0, 1.0)
        return tr

    def wait_traj(self, tr, settle=0.08, tol=0.01, timeout=1.0):
        self.sleep_until(tr.t1 + settle)

    def wait_still(self, vel_tol=0.012, hold=0.10, timeout=1.2):
        self.sleep_until(now() + hold)
        return True


    def go_guarded(self, q_target, err_stop=0.012, vfrac=0.10, alim=0.8, timeout=6.0, kind="place"):
        if self.pos:
            t0 = now()
            touch = self.uses_touch(kind)
            hit = self.move_blocking(q_target, touch=touch)
            log("  %s descent with %s took %.2f s%s" % (kind, "safe_move_to_touch" if touch else "safe_move_to_position", now() - t0, ", contact" if hit else ""))
            return hit
        qr, vr = self.ref()
        tr = time_path([qr, np.array(q_target, float)], min(vfrac, self.vfrac), alim, now(), v0=vr)
        self.set_traj(tr)
        self.sleep_until(tr.t1 + 0.12)
        return False

    def sleep_until(self, t):
        r = rospy.Rate(100)
        while now() < t and not rospy.is_shutdown():
            r.sleep()

    def width(self):
        return float(np.sum(self.arm.get_gripper_state()['position']))

    def gripper(self, cmd):
        self.wait_gripper()
        f = {'open': self.arm.open_gripper, 'close': self.arm.close_gripper}[cmd]
        self.grip_result = None
        self.grip_error = None
        self.grip_cmd = cmd
        if cmd == 'close':
            self.held_offset = None
        if not self.sim:
            self.grip_thread = None
            self.grip_result = f()
            return
        def execute():
            try:
                self.grip_result = f()
            except Exception as ex:
                self.grip_error = ex
        self.grip_thread = threading.Thread(target=execute, daemon=True)
        self.grip_thread.start()

    def wait_gripper(self):
        if self.grip_thread is not None:
            self.grip_thread.join()
        if self.grip_error is not None:
            raise self.grip_error

    def ensure_open(self):
        self.sleep_until(self.busy_until)
        self.gripper('open')
        self.wait_gripper()
        self.sleep_until(now() + self.grip_busy)
        self.busy_until = now()
        return True

    def close_on_block(self, issue=True, block_center=None):
        if issue:
            self.sleep_until(self.busy_until)
            self.gripper('close')
        self.wait_gripper()
        self.sleep_until(now() + self.grip_busy)
        w = self.width()
        if not self.sim and block_center is not None:
            Te = fk_T(self.q())
            self.held_offset = Te[:3, :3].T @ (np.asarray(block_center) - Te[:3, 3])
        self.busy_until = now()
        log("close_gripper returned; width %.4f m (log only); continuing to lift" % w)
        return w

    def open_release(self, w_grasp):
        self.sleep_until(self.busy_until)
        self.wait_gripper()
        self.grip_thread = None
        self.grip_cmd = 'open'
        attempts = 1 if self.sim else 2
        for attempt in range(1, attempts + 1):
            log("RELEASE: open_gripper %d/%d at placement; width before %.4f m" %
                (attempt, attempts, self.width()))
            # Call in the task thread; keep the arm at the placement pose.
            # The course wrapper's return value does not confirm physical release.
            self.grip_result = self.arm.open_gripper()
            if self.sim:
                self.sleep_until(now() + self.release_wait)
                self.held_offset = None
                self.busy_until = now()
                return True
            deadline = now() + self.release_wait
            opened_since = None
            rate = rospy.Rate(50)
            while now() < deadline and not rospy.is_shutdown():
                w = self.width()
                if np.isfinite(w) and w >= self.release_open_width:
                    if opened_since is None:
                        opened_since = now()
                    elif now() - opened_since >= 0.15:
                        log("RELEASE CONFIRMED: gripper open, width %.4f m; retreat may begin" % w)
                        self.held_offset = None
                        self.busy_until = now()
                        return True
                else:
                    opened_since = None
                rate.sleep()
            log("RELEASE: attempt %d/%d did not confirm opening; width %.4f m, wrapper returned %r" %
                (attempt, attempts, self.width(), self.grip_result))
            if rospy.is_shutdown():
                break
        raise ReleaseError("Gripper did not open after release commands (width %.4f m). Arm remains at placement; no retreat or next pickup." % self.width())


    def detect(self):
        T0e = fk_T(self.q())
        out = {}
        for name, P in self.detector.get_detections():
            out[name] = T0e @ self.H_ee_cam @ P
        if SPLIT_TEST[0]:
            split = {}
            for name, T in out.items():
                if name.startswith('rect'):
                    k = block_id(name)
                    for j, sgn in enumerate((1.0, -1.0)):
                        Th = T.copy()
                        Th[:3, 3] = T[:3, 3] + sgn * 0.0254 * T[:3, 0]
                        split["cube%d_%s" % (100 + 2 * k + j, name.split('_')[1])] = Th
                else:
                    split[name] = T
            out = split
        if PAIR_RECT[0]:
            out = merge_pairs(out, self.halves)
        return out, now()

    def detect_avg(self, n=6, dt=0.06):
        acc = {}
        last = {}
        for i in range(n):
            dets, t = self.detect()
            for name, T in dets.items():
                acc.setdefault(name, []).append(T[:3, 3].copy())
                last[name] = T
            if i < n - 1:
                self.sleep_until(now() + dt)
        out = {}
        for name, ps in acc.items():
            if len(ps) * 2 >= n:
                T = last[name].copy()
                T[:3, 3] = np.median(np.array(ps), axis=0)
                out[name] = T
        return out, now()


def move_time(rb, qa, qb):
    if rb.pos:
        return rb.pos_time(qa, qb) + 0.05 * float(np.abs(np.array(qb, float) - np.array(qa, float)).max())
    return time_path([qa, qb], rb.vfrac, rb.alim, 0.0).t1


def detect_best(rb, centre, omega, n=5, dt=0.05):
    samples = []
    for i in range(n):
        samples.append(rb.detect())
        if i < n - 1:
            rb.sleep_until(now() + dt)
    out = {}
    t_ref = samples[-1][1]
    for dets, t in samples:
        for name, T in dets.items():
            a = atan2(T[1, 3] - centre[1], T[0, 3] - centre[0]) + omega * (t_ref - t)
            if name not in out:
                out[name] = (a, T, t)
            else:
                d = (a - out[name][0] + pi) % (2 * pi) - pi
                if d * (1.0 if omega >= 0 else -1.0) > 0:
                    out[name] = (a, T, t)
    return {k: (v[1], v[2]) for k, v in out.items()}


def horiz(v):
    v = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def block_info(name, Tb):
    R = Tb[:3, :3]
    p = Tb[:3, 3].copy()
    if is_rect(name):
        long_axis = R[:, RECT_AXIS[0]]
        if abs(long_axis[2]) < 0.5:
            la = horiz(long_axis)
            f = np.cross(Z, la)
            return dict(name=name, p=p, rect=True, fingers=[f], long=la, upright=False)
        cols = [c for c in (horiz(R[:, i]) for i in range(3) if i != RECT_AXIS[0]) if c is not None]
        return dict(name=name, p=p, rect=True, fingers=cols, long=Z.copy(), upright=True)
    k = int(np.argmax(np.abs(R[2, :])))
    idx = [i for i in range(3) if i != k]
    u = horiz(R[:, idx[0]])
    v = np.cross(Z, u)
    return dict(name=name, p=p, rect=False, fingers=[u, v], long=None, upright=False)


def ee_pose(p, f, s, tilt, d):
    y = s * f
    a = -Z * cos(tilt) + d * sin(tilt)
    x = np.cross(y, a)
    R = np.column_stack([x, y, a])
    return pose(p, R)


def tilt_dirs(f, radial):
    d = np.cross(f, Z)
    if np.dot(d, radial) < 0:
        d = -d
    return d


def hand_up_x(T):
    return float(T[2, 0])
