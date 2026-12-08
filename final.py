import os
import sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from math import pi, sin, cos, atan2

import rospy
from core.interfaces import ArmController
from core.interfaces import ObjectDetector
from core.utils import time_in_seconds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kin import fk_T, ik, pose, rotz, DOWN, limit_margin, warmup, LOWER, UPPER
from pnp import Robot, Traj, time_path, log, block_info, ee_pose, tilt_dirs, hand_up_x, Z, now, move_time, detect_best, is_rect, block_id
import pnp
pnp.TOUCH[0] = "all"

def _is_sim():
    v = os.environ.get("HW", "")
    if v in ("0", "1"):
        return v == "0"
    try:
        return bool(rospy.get_param("/use_sim_time", False))
    except Exception:
        return True


SIM = _is_sim()
E = os.environ.get
POS = pnp.MOVE[0] != "stream"
CLOSE_LAT = float(E("CLOSE_LAT", "0.3"))
TOUCH_GRASP = POS and pnp.TOUCH[0] in ("all", "grasp")
HOVER_LEAD = float(E("HOVER_LEAD", "1.25" if TOUCH_GRASP else "1.0"))
XC = float(E("XC", "0.007" if TOUCH_GRASP else "0.0"))
DYN_AGE = float(E("DYN_AGE", "45" if POS else "32"))
MATCH = float(E("MATCH", "180"))
VFRAC = float(E("VFRAC", "0.24"))
ALIM = float(E("ALIM", "1.5"))
AUTO = E("AUTO", "0") == "1"
FULL = E("FULL", "0") == "1"
PHASES = E("PHASES", "static,dynamic" if (SIM or FULL) else "static")
HOVER_SLACK = float(E("HOVER_SLACK", "1.7" if POS else "2.2"))
LAG = float(E("LAG", "0.15"))
T_DESC = float(E("T_DESC", "1.4"))
AVG = E("AVG_FRAC", "0.15")
STATIC_FIRST = E("STATIC_FIRST", "1") == "1"
BANK = E("BANK", "0") == "1"
BANK_MAX = int(E("BANK_MAX", "1"))
RESCAN = E("RESCAN", "0" if (SIM or POS) else "1") == "1"
PRE_H = float(E("PRE_H", "0.035"))
RECTS = E("RECTS", "upright" if (SIM or FULL) else "skip")
if E("VERT", "") in ("0", "1"):
    RECTS = "upright" if E("VERT") == "1" else ("flat" if RECTS == "upright" else RECTS)
VERT = RECTS == "upright"
SKIP_RECT = RECTS == "skip"
RECT_WAIT = float(E("RECT_WAIT", "8"))
VERT_PHIS = [float(v) for v in E("VERT_PHIS", "0,0.6,-0.6,1.2,-1.2,1.8,-1.8,2.5,-2.5").split(",")]
CARRY_OK = float(E("CARRY_OK", "8.5"))
MAXB = int(E("MAXB", "99"))
GUARD_GRASP = E("GUARD_GRASP", "0" if SIM else "1") == "1"
NAVG = int(E("NAVG", "1" if SIM else "6"))
if AVG and float(AVG) > 0:
    pnp.AVG_FRAC[0] = float(AVG)
pnp.PAIR_RECT[0] = E("PAIR_RECT", "0" if SIM else "1") == "1"
pnp.SPLIT_TEST[0] = E("SPLIT_TEST", "0") == "1"
pnp.RECT_AXIS[0] = int(E("RECT_AXIS", "0"))
pnp.RECT_IDS.update(int(v) for v in E("RECT_IDS", "").split(",") if v.strip())
KNOT_V = float(E("KNOT_V", "0.4"))
OMEGA0 = 0.0523
TABLE_Z = float(E("TABLE_Z", "0.200"))
BLOCK = float(E("BLOCK", "0.0508" if SIM else "0.050"))
# Hardware places at the support surface, not 3 mm above it.
PLACE_GAP = 0.003 if SIM else 0.0


class Game:
    def __init__(self, robot, team):
        self.rb = robot
        self.s = 1.0 if team == 'blue' else -1.0
        s = self.s
        self.static_c = np.array([0.562, 0.169 * s])
        self.goal_c = np.array([0.562, float(os.environ.get("GOAL_Y", "-0.169")) * s])
        self.table_c = np.array([0.0, -0.990 * s])
        self.tower = np.array([float(os.environ.get("TOWER_X", "0.50")), float(os.environ.get("TOWER_Y", "-0.20")) * s])
        self.top = TABLE_Z
        self.count = 0
        self.placed = []
        self.omega = OMEGA0
        self.dyn = {}
        self.taken = set()
        self.t_end = None
        self.q_goal_seed = None
        self.grasp_w = None
        self.pl_cache = {}
        self.omega_good = False
        self.bias = np.zeros(2)
        self.miss = 0
        self.tower_id = 0
        self.hist = {}
        self.top_xy = None
        self.omega_ok = False
        self.static_infos = None
        self.cache = {}
        self.stuck_cache = set()
        self.q_goal0 = None
        g = self.goal_c
        self.spots = [np.array([g[0] + 0.068, g[1] + 0.068 * self.s]), np.array([g[0] + 0.068, g[1] - 0.07 * self.s]), np.array([g[0] - 0.06, g[1] + 0.078 * self.s])]
        self.static_done = set()
        self.static_left = 4
        self.q_scan = None
        self.q_obs = None
        self.vert_names = set()
        self.rect_wait = False
        self.under_xy = []
        self.empty_scans = 0
        self.bad_static = {}

    def left(self):
        return self.t_end - now()

    def mv(self):
        return pnp.MIN_DUR / pnp.SPEED_RATIO + self.rb.over

    def t_desc(self):
        return (self.rb.desc_nominal() + CLOSE_LAT) if self.rb.pos else T_DESC

    def make_knots(self, Tg, tg, seed, t_desc, t_hold, back):
        rb = self.rb
        if not rb.pos:
            return self.track_knots(Tg, tg, seed, t_desc, t_hold, back)
        knots = self.track_knots(Tg, tg, seed, HOVER_LEAD * rb.desc_nominal(), t_hold, back)
        if knots is None:
            return None
        knots[0] = (self.t_close(Tg, tg) - rb.desc_time(knots[0][1], knots[1][1]) - CLOSE_LAT, knots[0][1], knots[0][2])
        return knots

    def entry_ok(self, name, qh, qg, t_start, margin=0.004):
        rb = self.rb
        qh = np.array(qh, dtype=float)
        qg = np.array(qg, dtype=float)
        dur = rb.traj_time(qh, qg)
        h = np.array([BLOCK / 2] * 3)
        if is_rect(name):
            h[pnp.RECT_AXIS[0]] = BLOCK
        worst = 0.0
        t_shut = rb.desc_time(qh, qg) + CLOSE_LAT
        for tau in list(np.linspace(0.3, 1.0, 15)) + [0.5 + 0.5 * t_shut / dur, t_shut / dur]:
            sfrac = 1.0 if tau >= 1.0 else 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            T = fk_T(qh + (qg - qh) * sfrac)
            Tb = self.block_at(name, t_start + tau * dur)
            d = T[:3, :3].T @ (Tb[:3, 3] - T[:3, 3])
            Rb = T[:3, :3].T @ Tb[:3, :3]
            hx = float(np.abs(Rb[0, :]) @ h)
            hy = float(np.abs(Rb[1, :]) @ h)
            hz = float(np.abs(Rb[2, :]) @ h)
            if d[2] - hz > 0.014 or abs(d[0]) - hx > 0.013:
                continue
            need = abs(float(d[1])) + hy
            worst = max(worst, need)
            if need > 0.040 - margin:
                return False, worst
        return True, worst

    def t_close(self, Tg, tg):
        v = abs(self.omega) * float(np.linalg.norm(Tg[:2, 3] - self.table_c))
        return tg + XC / max(v, 0.004)

    def obst_pts(self, name, T):
        p = T[:3, 3]
        if not is_rect(name):
            return [p.copy()]
        la = T[:3, pnp.RECT_AXIS[0]]
        return [p.copy(), p + la * BLOCK / 2, p - la * BLOCK / 2]

    def lift_free(self, qa, qb, obst, carry):
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        za = fk_T(qa)[2, 3]
        for sfrac in (0.03, 0.08, 0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0):
            q = qa + (qb - qa) * sfrac
            if fk_T(q)[2, 3] < za - 0.0005:
                return "dips"
            for pt, r in self.hand_spheres(q, carry):
                for o in obst:
                    if np.linalg.norm(pt - o) < r + 0.045:
                        return "passes a neighbour"
        return ""

    def drop_straight(self, qa, qb):
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        pb = fk_T(qb)[:3, 3]
        z_prev = None
        for sfrac in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9):
            p = fk_T(qa + (qb - qa) * sfrac)[:3, 3]
            if np.hypot(p[0] - pb[0], p[1] - pb[1]) > 0.008 or (z_prev is not None and p[2] > z_prev + 0.0005):
                return False
            z_prev = p[2]
        return True

    def carry_wps(self, pl, via, obst):
        rb = self.rb
        start = rb.q()
        vert = bool(pl.get('vert'))
        carry = 0.058 if vert else 0.034
        qp = pl['qp']
        tail = ([pl['qhigh']] if pl.get('qhigh') is not None else []) + [pl['qpre']]
        opts = [("direct", [], tail)]
        tops = []
        if pl.get('qhigh') is None and not vert and pl.get('spot') is None:
            for dz in (0.10, 0.16, 0.22):
                Tt = fk_T(qp).copy()
                Tt[2, 3] += dz
                qt = ik(Tt, pl['qpre'], center_gain=0.0)
                if qt is not None and self.drop_straight(qt, qp):
                    tops.append((dz, qt))
        for dz, qt in tops:
            opts.append(("from %.0f cm above" % (dz * 100), [], [qt]))
        if via is not None:
            opts.append(("lift first", [via], tail))
            for dz, qt in tops:
                opts.append(("lift first, from %.0f cm above" % (dz * 100), [via], [qt]))
        if not rb.sim and via is not None:
            opts = [o for o in opts if o[1]]
        why = []
        for label, head, tl in opts:
            seq = [start] + head + tl
            bad = self.lift_free(seq[0], seq[1], obst, carry)
            if not bad and not all(self.path_clear(u, v, carry) for u, v in zip(seq[:-1], seq[1:])):
                bad = "passes the tower"
            if not bad:
                if why:
                    log("  carry: %s (%s)" % (label, "; ".join(why)))
                return head + tl
            why.append("%s %s" % (label, bad))
        log("  carry: no checked route (%s), using the default" % "; ".join(why))
        return ([via] if via is not None else []) + tail

    def scan_pose(self, cam_xy, z, yaw):
        R = rotz(yaw) @ DOWN
        cam = getattr(self.rb, 'H_ee_cam', None)
        off = R @ (np.array([cam[0, 3], cam[1, 3], 0.0]) if cam is not None else np.array([0.04243, 0.0, 0.0]))
        p = np.array([cam_xy[0] - off[0], cam_xy[1] - off[1], z])
        return pose(p, R)

    def solve(self, T, seeds):
        for sd in seeds:
            if sd is None:
                continue
            q = ik(T, sd)
            if q is not None:
                return q
        return None

    def plan_place(self, tilt, c, rect=False, q_from=None, spot=None, la=None):
        rb = self.rb
        vert = VERT and rect and spot is None and la is not None
        tp = (pi / 2 - tilt) if vert else tilt
        rise = 2 * BLOCK if vert else BLOCK
        if spot is not None:
            sxy = self.spots[spot]
            p = np.array([sxy[0], sxy[1], TABLE_Z + BLOCK / 2 + PLACE_GAP])
            rad = np.array([sxy[0], sxy[1], 0.0])
        else:
            txy = self.tower.copy()
            if self.top_xy is not None:
                off = self.tower - self.top_xy
                n_off = np.linalg.norm(off)
                if n_off > 0.012:
                    txy = self.top_xy + off / n_off * 0.012
            p = np.array([txy[0], txy[1], self.top + rise / 2 + PLACE_GAP])
            rad = np.array([self.tower[0], self.tower[1], 0.0])
        rad /= np.linalg.norm(rad)
        tan = np.cross(Z, rad)
        q_ref = rb.q() if q_from is None else q_from
        best = None
        frames = []
        if vert:
            if la[2] < 0:
                la = -la
            lx = float(la[0])
            for phi in VERT_PHIS:
                h = rad * cos(phi) + tan * sin(phi)
                a = -Z * sin(tilt) + h * cos(tilt)
                for sx in ((-1.0 if lx > 0 else 1.0,) if tilt > 1e-3 else (1.0, -1.0)):
                    x = sx * (cos(tilt) * Z + sin(tilt) * h)
                    y = np.cross(a, x)
                    R = np.column_stack([x, y, a])
                    if abs(float((R @ la)[2])) > 0.985:
                        frames.append(R)
        else:
            for y in (tan, -tan):
                a = -Z * cos(tp) + rad * sin(tp)
                x = np.cross(y, a)
                if tilt > 1e-3 and x[2] * c < 0:
                    continue
                frames.append(np.column_stack([x, y, a]))
        for R in frames:
            x, y, a = R[:, 0], R[:, 1], R[:, 2]
            pc = p.copy()
            key = float(np.dot(y, tan)) > 0
            T = pose(pc, R)
            seeds = [sd for sd in (self.q_goal_seed, self.q_goal0, rb.q()) if sd is not None]
            if vert:
                more = []
                for sd in seeds[:2]:
                    for q7 in (q_ref[6], q_ref[6] + pi / 2, q_ref[6] - pi / 2, q_ref[6] + pi, q_ref[6] - pi):
                        if LOWER[6] + 0.15 < q7 < UPPER[6] - 0.15:
                            s2 = np.array(sd, dtype=float).copy()
                            s2[6] = q7
                            more.append(s2)
                sols = [ik(T, sd) for sd in more + seeds]
                sols = sorted([q for q in sols if q is not None], key=lambda q: move_time(rb, q_ref, q) + (2.0 if limit_margin(q) < 0.12 else 0.0))
                uniq = []
                for q in sols:
                    if all(np.abs(q - u).max() > 0.05 for u in uniq):
                        uniq.append(q)
                sols = uniq
            else:
                qp = self.solve(T, seeds)
                sols = [qp] if qp is not None else []
            carry = 0.058 if vert else 0.032
            for qp in sols:
                Tpre = T.copy()
                Tpre[2, 3] += PRE_H
                qpre = ik(Tpre, qp, center_gain=0.0)
                if qpre is None:
                    Tpre = T.copy()
                    Tpre[:3, 3] -= a * 0.06
                    qpre = ik(Tpre, qp, center_gain=0.0)
                if qpre is None:
                    continue
                Tret = T.copy()
                Tret[:3, 3] -= a * 0.08
                qret = ik(Tret, qp, center_gain=0.0)
                if qret is None:
                    Tret = T.copy()
                    Tret[:3, 3] -= a * 0.05
                    qret = ik(Tret, qp, center_gain=0.0)
                if qret is None:
                    continue
                qview = None
                for back in ((0.24, 0.20, 0.16) if rect else (0.16, 0.13)):
                    Tv = T.copy()
                    Tv[:3, 3] -= a * back
                    qview = ik(Tv, qret, center_gain=0.0)
                    if qview is not None:
                        break
                qhigh = None
                clear = True
                if spot is not None:
                    Th = T.copy()
                    Th[2, 3] = max(self.top, TABLE_Z + BLOCK) + 0.15
                    qhigh = ik(Th, qpre, center_gain=0.0)
                    if qhigh is None:
                        continue
                else:
                    opts = ((0.09, 0.0), (0.12, 0.0), (0.07, 0.0), (0.08, 0.06)) if vert else ((0.0, 0.0),)
                    first = None
                    clear = False
                    for dz, bk in opts:
                        if dz == 0.0:
                            qh = None
                            dest = qpre
                        else:
                            Th = T.copy()
                            Th[2, 3] += dz
                            Th[:3, 3] -= a * bk
                            qh = ik(Th, qpre, center_gain=0.0)
                            if qh is None:
                                continue
                            dest = qh
                        if first is None:
                            first = (qh,)
                        if not vert or self.path_clear(q_ref, dest, carry):
                            qhigh = qh
                            clear = True
                            break
                    if not clear:
                        if first is None:
                            continue
                        qhigh = first[0]
                m = move_time(rb, q_ref, qp) + (2.0 if limit_margin(qp) < 0.12 else 0.0) + (0.6 if qhigh is not None else 0.0) + (0.0 if clear else 6.0)
                cost = m
                if vert and self.q_obs is not None:
                    q_leave = qret
                    cost += 0.5 * move_time(rb, q_leave, self.q_obs)
                    if not self.path_clear(q_leave, self.q_obs, top=self.top + rise):
                        cost += 3.0
                if best is None or cost < best['cost']:
                    best = dict(qp=qp, qpre=qpre, qret=qret, qview=qview, m=m, cost=cost, y=y.copy(), tilt=tp, target=p.copy(), key=key, spot=spot, qhigh=qhigh, vert=vert, rise=rise, clear=clear)
                if not vert:
                    break
        if best is None and vert:
            return self.plan_place(tilt, c, rect, q_from=q_from, spot=spot, la=None)
        return best

    def hand_spheres(self, q, carry=0.0):
        T = fk_T(q)
        p, x, y, a = T[:3, 3], T[:3, 0], T[:3, 1], T[:3, 2]
        pts = [(p + y * 0.045, 0.02), (p - y * 0.045, 0.02), (p - a * 0.16, 0.05), (p - a * 0.075 + x * 0.06, 0.035), (p - a * 0.075 - x * 0.06, 0.035)]
        for k in (-0.075, -0.0375, 0.0, 0.0375, 0.075):
            pts.append((p - a * 0.075 + y * k, 0.04))
        if carry > 0:
            pts.append((p, carry))
        return pts

    def path_clear(self, qa, qb, carry=0.0, n=10, top=None):
        top = self.top if top is None else top
        if top < TABLE_Z + 0.5 * BLOCK:
            return True
        txy = self.tower if self.top_xy is None else self.top_xy
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        for i in range(1, n + 1):
            q = qa + (qb - qa) * (i / float(n))
            for pt, r in self.hand_spheres(q, carry):
                if pt[2] - r < top + 0.008 and np.hypot(pt[0] - txy[0], pt[1] - txy[1]) < 0.036 + r + 0.012:
                    return False
        return True

    def exit_wps(self, retreat, dest):
        rb = self.rb
        start = np.array(retreat if retreat is not None else rb.ref()[0], dtype=float)
        base = [retreat] if retreat is not None else []
        if self.path_clear(start, dest):
            return base
        T = fk_T(start)
        lifts = []
        for dz in (0.10, 0.18):
            Tl = T.copy()
            Tl[2, 3] = max(T[2, 3], self.top + 0.04) + dz
            ql = ik(Tl, start, center_gain=0.0)
            if ql is not None:
                lifts.append(ql)
        rad = np.array([self.tower[0], self.tower[1], 0.0])
        rad /= np.linalg.norm(rad)
        tan = np.cross(Z, rad)
        qx = None
        for y in (tan, -tan):
            ax = -Z * cos(0.6) + rad * sin(0.6)
            Tx = pose(np.array([self.tower[0], self.tower[1], self.top + 0.16]) - rad * 0.14, np.column_stack([np.cross(y, ax), y, ax]))
            qc = ik(Tx, start)
            if qc is not None and (qx is None or np.abs(qc - start).max() < np.abs(qx - start).max()):
                qx = qc
        options = [[l] for l in lifts] + ([[qx]] if qx is not None else []) + [[l, qx] for l in lifts if qx is not None]
        for opt in options:
            seq = [start] + opt + [dest]
            if all(self.path_clear(u, v) for u, v in zip(seq[:-1], seq[1:])):
                log("  detour around the tower (%d extra waypoint%s)" % (len(opt), "" if len(opt) == 1 else "s"))
                return base + opt
        log("  no clear way around the tower found, lifting first")
        return base + (options[-1] if options else [])

    def grasp_candidates(self, info, tilts):
        p = info['p']
        rad = np.array([p[0], p[1], 0.0])
        rad /= np.linalg.norm(rad)
        out = []
        for tilt in tilts:
            for f in info['fingers']:
                d = tilt_dirs(f, rad)
                if tilt > 1e-3 and np.dot(d, rad) < 0.5:
                    continue
                for sg in (1.0, -1.0):
                    out.append((tilt, f, sg, d))
        return out

    def place(self, pl, w_grasp, rect=False, name=None, via=None, obst=None, off=None):
        rb = self.rb
        if rb.pos:
            rb.go(self.carry_wps(pl, via, obst or []), settle=0.05, tol=0.006)
        else:
            rb.go(([via] if via is not None else []) + ([pl['qhigh']] if pl.get('qhigh') is not None else []) + [pl['qpre']], settle=0.05, tol=0.006)
        rb.wait_still(vel_tol=0.05, hold=0.08, timeout=0.6)
        fp = np.array(rb.arm.get_gripper_state()['position'])
        delta = float(fp[0] - fp[1]) / 2.0
        if not 0.0015 < abs(delta) < 0.02:
            delta = 0.0
        Tp = fk_T(pl['qp'])
        shift = -delta * Tp[:3, 1]
        shift[2] = 0.0
        along = 0.0
        if off is not None and 0.002 < np.hypot(off[0], off[2]) < 0.02:
            shift = shift - (Tp[:3, 0] * off[0] + Tp[:3, 2] * off[2])
            along = float(off[0])
        if not rb.sim and rb.held_offset is not None:
            # Include vertical offset when fingers grasp above/below block centre.
            # This is estimated from the last stationary block observation and FK.
            shift = -Tp[:3, :3] @ rb.held_offset
        if np.linalg.norm(shift) > (0.0015 if rb.sim else 1e-6):
            fixed = {}
            ok = True
            for k in ('qp', 'qpre', 'qret', 'qview'):
                if pl.get(k) is None:
                    fixed[k] = None
                    continue
                Tk = fk_T(pl[k])
                Tk[:3, 3] += shift
                qk = ik(Tk, pl[k], center_gain=0.0)
                if qk is None:
                    if k in ('qp', 'qpre'):
                        ok = False
                        break
                    fixed[k] = pl[k]
                else:
                    fixed[k] = qk
            if ok:
                pl = dict(pl)
                pl.update(fixed)
                if not rb.pos:
                    rb.go([pl['qpre']], settle=0.05, tol=0.004)
                log("  block sits %+.1f mm off centre between the fingers and %+.1f mm along them, hand shifted to compensate" % (delta * 1e3, along * 1e3))
        fp = np.array(rb.arm.get_gripper_state()['position'])
        Te = fk_T(rb.q())
        print("HOLDREC %s %.3f %.4f %.4f %.4f %.4f %.4f %.5f %.5f %.2f" % (name, now(), Te[0, 3], Te[1, 3], Te[2, 3], Te[0, 1], Te[1, 1], fp[0], fp[1], pl['tilt']), flush=True)
        contact = rb.go_guarded(pl['qp'])
        rb.wait_still(hold=0.08, timeout=0.6)
        if contact:
            log("contact during final descent, releasing here")
        rb.open_release(w_grasp)
        rb.sleep_until(now() + 0.12)
        log("RELEASE: command sequence finished; retreating from placement before the next pickup")
        rb.go([pl['qret']], settle=0.10, tol=0.006)
        if pl.get('spot') is not None:
            return self.after_bank(pl, name, rect)
        rise = pl.get('rise', BLOCK)
        self.top += rise
        if pl.get('vert') and name is not None:
            self.vert_names.add(name)
            log("  %s set upright" % name)
        self.count += 1
        self.q_goal_seed = pl['qp']
        log("placement command #%d completed; planned tower top %.3f, max track err %.3f" % (self.count, self.top, rb.max_err))
        return pl['qret']

    def after_bank(self, pl, name, rect):
        spot = pl['spot']
        Te = fk_T(pl['qp'])
        Tb = np.eye(4)
        ax = np.array([Te[0, 1], Te[1, 1], 0.0])
        ax /= np.linalg.norm(ax)
        Tb[:3, 0] = np.cross(ax, Z)
        Tb[:3, 1] = ax
        Tb[:3, 2] = Z
        Tb[:3, 3] = [self.spots[spot][0], self.spots[spot][1], TABLE_Z + BLOCK / 2]
        self.cache[spot] = dict(name=name, T=Tb, rect=rect)
        log("bank placement command completed for %s (spot %d), %d banked" % (name, spot, len(self.cache)))
        self.pl_cache = {}
        return pl['qret']

    def restack_cycle(self, retreat):
        rb = self.rb
        spot = sorted([k for k in self.cache if k not in self.stuck_cache], key=lambda k: (self.cache[k]['rect'], k))[0]
        item = self.cache[spot]
        info = block_info(item['name'], item['T'])
        p = info['p'].copy()
        p[2] = TABLE_Z + BLOCK / 2
        info['p'] = p
        tilts = [0.0, 0.35, 0.55] if self.top < TABLE_Z + 6.5 * BLOCK else [0.6, 0.45, 0.75]
        want_vert = VERT and item['rect']
        if want_vert:
            tilts = [0.0, 0.55, 0.75, 0.4]
        best = None
        for tilt, f, sg, d in self.grasp_candidates(info, tilts):
            if best is not None and tilt > best['tilt'] + 1e-6 and not want_vert:
                break
            Tg = ee_pose(p, f, sg, tilt, d)
            qg = self.solve(Tg, [self.q_goal_seed, self.q_goal0, rb.q()])
            if qg is None:
                continue
            Tpre = Tg.copy()
            Tpre[:3, 3] -= Tg[:3, 2] * 0.09
            qpre = ik(Tpre, qg, center_gain=0.0)
            if qpre is None:
                continue
            Thi = Tg.copy()
            Thi[2, 3] = self.top + 0.15
            qhi = ik(Thi, qpre, center_gain=0.0)
            if qhi is None:
                continue
            pl = self.plan_place(tilt, hand_up_x(Tg), item['rect'], q_from=qg, la=(Tg[:3, :3].T @ info['long']) if item['rect'] else None)
            if pl is None:
                continue
            m = move_time(rb, rb.q(), qg) + pl['m'] + (100.0 if (want_vert and not pl.get('vert')) else 0.0)
            to_tower = self.tower - p[:2]
            if self.top > TABLE_Z + 1.5 * BLOCK and abs(float(np.dot(to_tower / np.linalg.norm(to_tower), f[:2]))) > 0.6:
                m += 6.0
            if best is None or m < best['m']:
                best = dict(qg=qg, qpre=qpre, pl=pl, m=m, qhi=qhi, tilt=tilt)
        if best is None:
            log("no plan to restack %s, leaving it banked" % item['name'])
            self.stuck_cache.add(spot)
            return retreat
        rb.go(self.exit_wps(retreat, best['qhi']) + [best['qhi'], best['qpre']], settle=0.05, tol=0.01)
        rb.ensure_open()
        rb.go_guarded(best['qg'], kind="grasp")
        w = rb.close_on_block(block_center=p)
        log("restack grasp %s width %.4f" % (item['name'], w))
        del self.cache[spot]
        rb.go([best['qhi']], settle=0.0, tol=0.03)
        return self.place(best['pl'], w, item['rect'], item['name'], via=None)



    def static_cycle(self, retreat):
        rb = self.rb
        q_scan = self.q_scan
        if RESCAN or self.static_infos is None:
            rb.go(self.exit_wps(retreat, q_scan) + [q_scan], settle=0.05, tol=0.004)
            retreat = None
            rb.wait_still()
            dets, t = rb.detect_avg(NAVG) if NAVG > 1 else rb.detect()
            found = {n: T for n, T in dets.items() if 'static' in n and np.linalg.norm(T[:2, 3] - self.static_c) < 0.2 and T[2, 3] > TABLE_Z - 0.02}
            for n, T in found.items():
                if T[2, 3] > TABLE_Z + BLOCK * 1.1 and all(np.linalg.norm(T[:2, 3] - u) > 0.03 for u in self.under_xy):
                    self.under_xy.append(T[:2, 3].copy())
            for n, T in found.items():
                if T[2, 3] < TABLE_Z + BLOCK * 0.9 and not is_rect(n) and any(np.linalg.norm(T[:2, 3] - u) < 0.075 for u in self.under_xy):
                    if not any(np.linalg.norm(T2[:2, 3] - T[:2, 3]) < 0.075 and T2[2, 3] > TABLE_Z + BLOCK * 1.1 for T2 in found.values()):
                        pnp.RECT_IDS.add(block_id(n))
                        log("  %s was under a stacked block, treating it as the rectangular block" % n)
            self.static_infos = [block_info(n, T) for n, T in found.items()]
            for i in self.static_infos:
                i['T'] = found[i['name']]
            if not rb.sim:
                log("  static scan: " + ", ".join("%s (%.3f %.3f %.3f)%s" % (i['name'], i['p'][0], i['p'][1], i['p'][2], " RECT" if i['rect'] else "") for i in self.static_infos))
        infos = [i for i in self.static_infos if i['name'] not in self.static_done and self.bad_static.get(i['name'], 0) < 2]
        if SKIP_RECT:
            infos = [i for i in infos if not i['rect']]
            covered = [i for i in infos if any(o is not i and o['p'][2] > i['p'][2] + 0.03 and np.linalg.norm(o['p'][:2] - i['p'][:2]) < 0.075 for o in infos)]
            infos = [i for i in infos if not any(i is c for c in covered)]
        self.static_left = len(infos)
        if not infos:
            if not rb.sim and self.empty_scans < 2 and len(self.static_done) < 3:
                self.empty_scans += 1
                self.static_left = 1
                self.static_infos = None
                log("  no static block to pick in this scan, looking again")
            return retreat
        self.empty_scans = 0
        info = sorted(infos, key=lambda i: (i['rect'], -i['p'][2]))[0]
        p = info['p'].copy()
        p[2] = TABLE_Z + BLOCK / 2 + BLOCK * round((p[2] - TABLE_Z - BLOCK / 2) / BLOCK)
        info['p'] = p
        others = [o['p'] for o in infos if o is not info and abs(o['p'][2] - p[2]) < 0.03]
        best = None
        for tilt_set in (([0.0], [0.55, 0.75, 0.4]) if (VERT and info['rect']) else ([0.0],)):
            if best is not None and best['pl'].get('vert'):
                break
            for tilt, f, sg, d in self.grasp_candidates(info, tilt_set):
                Tg = ee_pose(p, f, sg, tilt, d)
                qg = self.solve(Tg, [q_scan, rb.q()])
                if qg is None:
                    continue
                Tpre = Tg.copy()
                Tpre[2, 3] += 0.09
                qpre = ik(Tpre, qg, center_gain=0.0)
                if qpre is None:
                    continue
                pl = self.plan_place(tilt, hand_up_x(Tg), info['rect'], q_from=qg, la=(Tg[:3, :3].T @ info['long']) if info['rect'] else None)
                if pl is None:
                    continue
                m = move_time(rb, rb.q(), qg) + pl['m'] + (2.0 if limit_margin(qg) < 0.12 else 0.0)
                for o in others:
                    v = o[:2] - p[:2]
                    dist = np.linalg.norm(v)
                    if dist < 0.16 and abs(np.dot(v / dist, f[:2])) > 0.5:
                        m += 5.0
                if not pl.get('vert') and tilt > 1e-3:
                    continue
                m += 0.0 if pl.get('vert') or not (VERT and info['rect']) else 100.0
                if best is None or m < best['m']:
                    best = dict(qg=qg, qpre=qpre, pl=pl, m=m, Tg=Tg)
        if VERT and info['rect'] and (best is None or not best['pl'].get('vert')) and self.rect_can_wait():
            if not self.rect_wait:
                log("%s cannot be set upright at this height yet, leaving it for later" % info['name'])
            self.rect_wait = True
            return retreat
        if best is None:
            log("no plan for", info['name'])
            self.static_done.add(info['name'])
            self.static_left -= 1
            return None
        if GUARD_GRASP or rb.pos:
            rb.go(self.exit_wps(retreat, best['qpre']) + [best['qpre']], settle=0.05, tol=0.01)
            rb.ensure_open()
            rb.wait_still(vel_tol=0.03, hold=0.1, timeout=0.8)
            rb.go_guarded(best['qg'], vfrac=0.12, kind="grasp")
            rb.wait_still(hold=0.08, timeout=0.6)
        else:
            rb.go(self.exit_wps(retreat, best['qpre']) + [best['qpre']], settle=0.05, tol=0.01)
            rb.ensure_open()
            rb.go([best['qg']], settle=0.10, tol=0.004)
        w = rb.close_on_block(block_center=p)
        log("static grasp", info['name'], "width %.4f" % w)
        self.static_done.add(info['name'])
        self.static_left -= 1
        if not rb.sim and not RESCAN and not SKIP_RECT and p[2] > TABLE_Z + BLOCK:
            self.static_infos = None
        obst = [pt for o in (self.static_infos or infos) if o is not info and o['name'] not in self.static_done for pt in self.obst_pts(o['name'], o['T'])]
        return self.place(best['pl'], w, info['rect'], info['name'], via=best['qpre'], obst=obst)

    def rect_can_wait(self):
        return 'dynamic' in PHASES and self.top < TABLE_Z + 6.5 * BLOCK and self.left() > 55.0

    def block_at(self, name, t):
        rec = self.dyn[name]
        Tb, t0 = rec['T'], rec['t']
        dth = rec.get('w', self.omega) * (t - t0)
        R = rotz(dth)
        T = np.eye(4)
        T[:3, :3] = R @ Tb[:3, :3]
        c = np.array([self.table_c[0], self.table_c[1], 0.0])
        T[:3, 3] = c + R @ (Tb[:3, 3] - c)
        T[2, 3] = TABLE_Z + BLOCK / 2
        return T

    def on_table(self, T):
        return np.linalg.norm(T[:2, 3] - self.table_c) < 0.33 and T[2, 3] < TABLE_Z + 0.06

    def observe(self, dt=0.3):
        rb = self.rb
        c = self.table_c
        ang = lambda T: atan2(T[1, 3] - c[1], T[0, 3] - c[0])
        wrap = lambda a: (a + pi) % (2 * pi) - pi
        rb.wait_still()
        best = detect_best(rb, c, self.omega, n=max(3, int(dt / 0.05)), dt=0.05)
        seen = []
        rates = []
        for n, (T, t) in best.items():
            if 'dynamic' not in n or n in self.taken or not self.on_table(T):
                continue
            seen.append(n)
            r = float(np.linalg.norm(T[:2, 3] - c))
            h = self.hist.setdefault(n, [])
            if h and abs(h[-1][2] - r) > 0.012:
                del h[:]
            h.append((t, ang(T), r))
            while h and t - h[0][0] > 45.0:
                h.pop(0)
            if len(h) >= 2 and t - h[0][0] >= 6.0:
                gap = t - h[0][0]
                res = wrap(ang(T) - h[0][1] - self.omega * gap)
                if abs(res) < 0.3:
                    rates.append(self.omega + res / gap)
            self.dyn[n] = dict(T=T, t=t - LAG)
        if rates:
            self.omega = float(np.median(rates))
            self.omega_ok = True
        for n in list(self.dyn):
            if n not in self.taken and n not in seen and now() - self.dyn[n]['t'] > 60.0:
                del self.dyn[n]
        return len(seen)

    def measure_omega(self, gap=2.0):
        rb = self.rb
        c = self.table_c
        ang = lambda T: atan2(T[1, 3] - c[1], T[0, 3] - c[0])
        rb.wait_still()
        a = detect_best(rb, c, self.omega, n=4, dt=0.05)
        rb.sleep_until(now() + gap)
        b = detect_best(rb, c, self.omega, n=4, dt=0.05)
        rates = []
        for n, (T2, t2) in b.items():
            if n in a and 'dynamic' in n and self.on_table(T2) and self.on_table(a[n][0]) and t2 - a[n][1] > 0.5 * gap:
                d = (ang(T2) - ang(a[n][0]) + pi) % (2 * pi) - pi
                rates.append(d / (t2 - a[n][1]))
        if rates:
            w = float(np.median(rates))
            if 0.015 < abs(w) < 0.1:
                self.omega = w
                self.omega_ok = True
        seen = 0
        for n, (T2, t2) in b.items():
            if 'dynamic' in n and n not in self.taken and self.on_table(T2):
                self.dyn[n] = dict(T=T2, t=t2 - LAG)
                self.hist.setdefault(n, []).append((t2, ang(T2), float(np.linalg.norm(T2[:2, 3] - c))))
                seen += 1
        log("turntable speed measured: %.4f rad/s from %d blocks" % (self.omega, len(rates)))
        return seen

    def place_cached(self, tilt, c, rect, q_from, spot=None, la=None):
        key = (self.count, round(tilt, 3), c > 0, rect, spot, len(self.cache), None if la is None else tuple(np.round(la, 2)))
        if key not in self.pl_cache:
            self.pl_cache[key] = self.plan_place(tilt, c, rect, q_from=q_from, spot=spot, la=la)
        return self.pl_cache[key]

    def track_knots(self, Tg, tg, seed, t_desc, t_hold, back):
        c3 = np.array([self.table_c[0], self.table_c[1], 0.0])
        a = Tg[:3, 2]
        knots = []
        for dtk, bk in ((-t_desc, back), (0.0, 0.0), (0.45, 0.0), (0.9, 0.0), (t_hold, 0.0)):
            Rk = rotz(self.omega * dtk)
            Tk = np.eye(4)
            Tk[:3, :3] = Rk @ Tg[:3, :3]
            Tk[:3, 3] = c3 + Rk @ (Tg[:3, 3] - c3) - (Rk @ a) * bk
            qk = ik(Tk, seed if not knots else knots[-1][1], max_iter=60, center_gain=0.0)
            if qk is None:
                return None
            knots.append((tg + dtk, qk, Tk))
        for (ta, qa, _), (tb, qb, _) in zip(knots[:-1], knots[1:]):
            if np.abs(qb - qa).max() / (tb - ta) > KNOT_V:
                return None
        return knots

    def plan_dynamic(self, name, tilts, t_min, t_desc=None, t_hold=1.3, horizon=14.0, step=1.0, back=0.14, spot=None):
        t_desc = self.t_desc() if t_desc is None else t_desc
        rb = self.rb
        qr, vr = rb.ref()
        shoulder = np.array([0.0, 0.0, 0.333])
        for tg in np.arange(t_min, t_min + horizon, step):
            Tb = self.block_at(name, tg)
            info = block_info(name, Tb)
            p = info['p']
            if np.hypot(p[0], p[1]) > 0.87:
                continue
            rel = p[:2] - self.table_c
            up = -np.array([-rel[1], rel[0]]) * (1.0 if self.omega >= 0 else -1.0)
            cands = self.grasp_candidates(info, tilts)
            cands.sort(key=lambda cd: (tilts.index(cd[0]), -float(np.dot(ee_pose(p, cd[1], cd[2], cd[0], cd[3])[:2, 0], up))))
            slow = None
            for tilt, f, sg, d in cands:
                Tg = ee_pose(p, f, sg, tilt, d)
                a = Tg[:3, 2]
                if rb.pos and abs(float(np.dot(Tg[:2, 0], up))) < 0.7 * np.linalg.norm(Tg[:2, 0]) * np.linalg.norm(up):
                    continue
                if np.linalg.norm(p - a * 0.21 - shoulder) > 0.85:
                    continue
                qg = self.solve(Tg, [self.q_table_seed, qr])
                if qg is None:
                    continue
                knots = self.make_knots(Tg, tg, qg, t_desc, t_hold, back)
                if knots is None:
                    continue
                td = t_desc
                if rb.pos:
                    fits, need = self.entry_ok(name, knots[0][1], knots[1][1], knots[0][0])
                    if not fits:
                        continue
                dur = rb.path_time([qr, knots[0][1]], vr)
                if now() + dur + HOVER_SLACK > knots[0][0]:
                    continue
                pl = self.place_cached(tilt, hand_up_x(Tg), info['rect'], knots[1][1] if rb.pos else knots[-1][1], spot, la=(Tg[:3, :3].T @ info['long']) if info['rect'] else None)
                if pl is None:
                    continue
                kl = knots[1] if rb.pos else knots[-1]
                Tl = kl[2].copy()
                Tl[2, 3] += 0.08
                ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                if ql is None:
                    Tl = kl[2].copy()
                    Tl[:3, 3] -= Tl[:3, 2] * 0.08
                    ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                if ql is None:
                    continue
                res = dict(name=name, tg=tg, knots=knots, pl=pl, ql=ql, tilt=tilt, dur=dur, cand=(tilt, f, sg, d), t_desc=td, t_hold=t_hold, back=back, rect=info['rect'])
                if pl['m'] <= CARRY_OK:
                    return res
                if slow is None or pl['m'] < slow['pl']['m']:
                    slow = res
            if slow is not None:
                return slow
        return None

    def earliest(self, name, t_min, horizon=22.0, step=0.5):
        for tg in np.arange(t_min, t_min + horizon, step):
            p = self.block_at(name, tg)[:3, 3]
            if np.hypot(p[0], p[1]) < 0.86:
                return float(tg)
        return None

    def refine(self, pln):
        rb = self.rb
        name = pln['name']
        rb.wait_still(hold=0.06)
        best = detect_best(rb, self.table_c, self.omega, n=4, dt=0.04)
        if name not in best or not self.on_table(best[name][0]):
            log("  no refine: %s not visible from hover" % name)
            return False
        for n2, (T2, t2) in best.items():
            if n2 != name and 'dynamic' in n2 and n2 not in self.taken and self.on_table(T2):
                self.dyn[n2] = dict(T=T2, t=t2 - LAG)
        dets = {name: best[name][0]}
        t = best[name][1]
        old = self.block_at(name, t - LAG)
        self.dyn[name] = dict(T=dets[name], t=t - LAG)
        Tb = self.block_at(name, pln['tg'])
        info = block_info(name, Tb)
        tilt, f0, sg, d0 = pln['cand']
        best = None
        for f in info['fingers']:
            for sgn in (1.0, -1.0):
                rad = np.array([info['p'][0], info['p'][1], 0.0])
                rad /= np.linalg.norm(rad)
                d = tilt_dirs(f, rad)
                Tg = ee_pose(info['p'], f, sgn, tilt, d)
                dev = np.linalg.norm(Tg[:3, :3] - pln['knots'][1][2][:3, :3])
                if best is None or dev < best[0]:
                    best = (dev, Tg)
        if best is None or best[0] > 0.6:
            return False
        knots = self.make_knots(best[1], pln['tg'], pln['knots'][1][1], pln['t_desc'], pln['t_hold'], pln['back'])
        if knots is None or np.abs(knots[1][1] - pln['knots'][1][1]).max() > 0.12 or np.abs(knots[0][1] - pln['knots'][0][1]).max() > 0.12:
            return False
        shift = np.linalg.norm(old[:2, 3] - dets[name][:2, 3])
        log("  refined %s at hover: prediction was off by %.1f mm" % (name, shift * 1e3))
        pln['knots'] = knots
        return True

    def ambush(self, pln, wait=5.0):
        rb = self.rb
        name = pln['name']
        t_end = now() + wait
        rb.wait_still(vel_tol=0.05, hold=0.06, timeout=0.8)
        tilt, f0, sg0, d0 = pln['cand']
        while now() < t_end and not rospy.is_shutdown():
            best = detect_best(rb, self.table_c, self.omega, n=3, dt=0.04)
            if name in best and self.on_table(best[name][0]):
                self.dyn[name] = dict(T=best[name][0], t=best[name][1] - LAG)
                for extra in ((self.mv() + 0.8, self.mv() + 1.6) if rb.pos else (0.5, 1.0, 1.6)):
                    tg = now() + (self.t_desc() if rb.pos else pln['t_desc']) + extra
                    info = block_info(name, self.block_at(name, tg))
                    choice = None
                    for f in info['fingers']:
                        for sgn in (1.0, -1.0):
                            rad = np.array([info['p'][0], info['p'][1], 0.0])
                            rad /= np.linalg.norm(rad)
                            Tg = ee_pose(info['p'], f, sgn, tilt, tilt_dirs(f, rad))
                            dev = np.linalg.norm(Tg[:3, :3] - fk_T(rb.q())[:3, :3])
                            if choice is None or dev < choice[0]:
                                choice = (dev, Tg)
                    if choice is None or choice[0] > 0.8:
                        continue
                    knots = self.make_knots(choice[1], tg, rb.q(), pln['t_desc'], pln['t_hold'], pln['back'])
                    if knots is None:
                        continue
                    kl = knots[1] if rb.pos else knots[-1]
                    Tl = kl[2].copy()
                    Tl[2, 3] += 0.08
                    ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                    if ql is None:
                        Tl = kl[2].copy()
                        Tl[:3, 3] -= Tl[:3, 2] * 0.08
                        ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                    if ql is None:
                        continue
                    rb.go([knots[0][1]], settle=0.0, tol=0.02, wait=False)
                    pln['knots'] = knots
                    pln['tg'] = tg
                    pln['ql'] = ql
                    log("  %s came into view at the hover, grasp rescheduled in %.1f s" % (name, tg - now()))
                    return True
            rb.sleep_until(now() + 0.15)
        return False

    def obs_config(self):
        s = self.s
        p = np.array([0.0, -0.52 * s, 0.58])
        f = np.array([1.0, 0.0, 0.0])
        d = np.array([0.0, -s, 0.0])
        best = None
        for sg in (1.0, -1.0):
            T = ee_pose(p, f, sg, 0.6, d)
            for seed in (self.rb.q(), np.array([-1.3 * s, 0.2, -0.2 * s, -1.5, 0.2 * s, 2.2, 0.8]), np.array([-1.3 * s, 0.2, -0.2 * s, -1.5, 0.2 * s, 2.2, -0.8])):
                q = ik(T, seed)
                if q is not None and (best is None or limit_margin(q) > limit_margin(best)):
                    best = q
        return best

    def static_need(self):
        rb = self.rb
        if rb.pos:
            return 3 * self.mv() + rb.desc_nominal() + 3.5
        t = time_path([rb.ref()[0], self.q_scan], rb.vfrac, rb.alim, 0.0).t1
        if self.q_goal_seed is not None:
            t += time_path([self.q_scan, self.q_goal_seed], rb.vfrac, rb.alim, 0.0).t1
        else:
            t += 4.0
        return t + 6.5

    def progress(self, name, t):
        p = self.block_at(name, t)[:2, 3] - self.table_c
        near = -self.table_c
        a = atan2(p[1], p[0]) - atan2(near[1], near[0])
        return ((a + pi) % (2 * pi) - pi) * (1.0 if self.omega >= 0 else -1.0)

    def best_dynamic(self, extra=0.0, spot=None):
        rb = self.rb
        t_plan = now()
        tilts = [0.0, 0.35, 0.55, 0.75] if (spot is not None or self.top < TABLE_Z + 5.5 * BLOCK) else [0.6, 0.75, 0.45]
        tilts_rect = [0.55, 0.6, 0.45, 0.35] if (spot is not None or self.top < TABLE_Z + 9.5 * BLOCK) else [0.6, 0.55, 0.7]
        qr0 = rb.ref()[0]
        travel = rb.path_time([qr0, self.q_obs]) if np.abs(qr0 - self.q_obs).max() > 0.05 else 0.0
        t_min = max(t_plan + travel + HOVER_SLACK + 0.4 + self.t_desc() + extra + self.lead, rb.busy_until + 0.3)
        cands = []
        for name in list(self.dyn):
            if name in self.taken or t_plan - self.dyn[name]['t'] > DYN_AGE or (SKIP_RECT and is_rect(name)):
                continue
            te = self.earliest(name, t_min)
            if te is not None:
                cands.append((te, -self.progress(name, te), name))
        plans = []
        best_tg = None
        for te, _, name in sorted(cands):
            if best_tg is not None and te > best_tg + (max(0.6, RECT_WAIT) if is_rect(name) else 0.6):
                continue
            pln = self.plan_dynamic(name, tilts_rect if is_rect(name) else tilts, te, spot=spot)
            if pln is not None:
                pln['prog'] = self.progress(name, pln['tg'])
                plans.append(pln)
                best_tg = pln['tg'] if best_tg is None else min(best_tg, pln['tg'])
        if not plans:
            return None
        tg0 = min(p['tg'] for p in plans)
        near = [p for p in plans if p['tg'] <= tg0 + 0.6]
        rects = [p for p in plans if p['rect'] and p['tg'] <= tg0 + RECT_WAIT]
        if rects:
            near = [min(rects, key=lambda p: p['tg'])]
        pln = max(near, key=lambda p: p['prog'])
        pln['t_plan'] = now() - t_plan
        return pln

    def dynamic_cycle(self, retreat, pln):
        rb = self.rb
        q_obs = self.q_obs
        name = pln['name']
        log("target %s tg in %.2f s tilt %.2f (planning %.2f s, obs age %.1f s)" % (name, pln['tg'] - now(), pln['tilt'], pln['t_plan'], now() - self.dyn[name]['t']))
        wps = self.exit_wps(retreat, pln['knots'][0][1]) + [pln['knots'][0][1]]
        need = rb.path_time([rb.ref()[0]] + wps)
        if now() + need + (1.2 if rb.pos else 1.5) > pln['knots'][0][0]:
            self.lead = min(self.lead + 0.5, 3.0)
            log("plan too late, lead %.1f" % self.lead)
            return retreat
        self.lead = max(self.lead - 0.25, 0.0)
        rb.go(wps, settle=0.05, tol=0.01)
        rb.ensure_open()
        age = now() - self.dyn[name]['t']
        refined = False
        if pln['knots'][0][0] - now() > 0.35:
            refined = self.refine(pln)
        if not refined and age > 10.0:
            refined = self.ambush(pln, wait=min(14.0, max(5.0, pln['knots'][0][0] - now() + 2.5)))
            if not refined:
                log("  no fresh view of %s (obs age %.1f s), observing again" % (name, age))
                rb.go([q_obs], settle=0.05, tol=0.004)
                self.observe(0.25)
                return None
        if rb.pos:
            return self.dynamic_grasp_pos(pln)
        knots = pln['knots']
        if now() > knots[0][0] + 0.05:
            log("arrived late at hover")
            return None
        rb.sleep_until(knots[0][0])
        Tgk = knots[1][2]
        print("GRASPREC %s %.3f %.4f %.4f %.4f" % (name, pln['tg'], Tgk[0, 3], Tgk[1, 3], atan2(Tgk[1, 1], Tgk[0, 1])), flush=True)
        times = [k[0] for k in knots[1:]]
        qs = [k[1] for k in knots[1:]]
        v1 = (qs[-1] - qs[-2]) / (times[-1] - times[-2])
        rb.reset_err()
        rb.go_timed(times, qs, v1=v1)
        rb.sleep_until(pln['tg'] - 0.10)
        rb.gripper('close')
        w = rb.close_on_block(issue=False)
        log("dyn grasp %s width %.4f, track err %.3f" % (name, w, rb.reset_err()))
        self.taken.add(name)
        return self.place(pln['pl'], w, pln['rect'], name, via=pln['ql'])

    def dynamic_grasp_pos(self, pln):
        rb = self.rb
        q_obs = self.q_obs
        name = pln['name']
        Tgk = pln['knots'][1][2]
        qg = pln['knots'][1][1]
        t_c = self.t_close(Tgk, pln['tg'])
        t_go = t_c - (rb.desc_time(rb.q(), qg) + CLOSE_LAT)
        if now() > t_go + 1.2:
            log("arrived late at hover (%.1f s)" % (now() - t_go))
            return None
        if now() > t_go + 0.3:
            log("  %.1f s late at hover" % (now() - t_go))
        rb.sleep_until(t_go)
        print("GRASPREC %s %.3f %.4f %.4f %.4f" % (name, pln['tg'], Tgk[0, 3], Tgk[1, 3], atan2(Tgk[1, 1], Tgk[0, 1])), flush=True)
        rb.reset_err()
        t0 = now()
        touch = rb.uses_touch("grasp")
        hit = rb.move_blocking(qg, touch=touch)
        short = float(fk_T(rb.q())[2, 3] - Tgk[2, 3])
        log("  grasp descent with %s took %.2f s, ended %.2f s before the planned closing time%s" % ("safe_move_to_touch" if touch else "safe_move_to_position", now() - t0, t_c - CLOSE_LAT - now(), (", contact %.0f mm above the grasp height" % (short * 1e3)) if hit else ""))
        t_issue = now()
        rb.gripper('close')
        w = rb.close_on_block(issue=False)
        log("dyn grasp %s width %.4f" % (name, w))
        self.taken.add(name)
        Th = fk_T(rb.q())
        d = self.block_at(name, t_issue + CLOSE_LAT)[:3, 3] - Th[:3, 3]
        d[2] = 0.0
        off = Th[:3, :3].T @ d
        obst = [pt for n in self.dyn if n != name and n not in self.taken and now() - self.dyn[n]['t'] < 60.0 for pt in self.obst_pts(n, self.block_at(n, now()))]
        return self.place(pln['pl'], w, pln['rect'], name, via=pln['ql'], obst=obst, off=off)

    def run(self):
        rb = self.rb
        self.lead = 0.0
        self.q_scan = ik(self.scan_pose(self.static_c, 0.50, 0.0), rb.q())
        self.q_obs = self.obs_config()
        self.q_table_seed = self.q_obs
        log("gripper width at start %.4f" % rb.width())
        rb.ensure_open()
        retreat = None
        self.q_goal0 = ik(pose([self.tower[0], self.tower[1], 0.45], rotz(atan2(self.tower[1], self.tower[0])) @ DOWN), rb.q())
        if 'dynamic' in PHASES and self.q_obs is not None and not STATIC_FIRST:
            rb.go([self.q_obs], settle=0.05, tol=0.004)
            self.measure_omega()
            n = self.observe(0.3)
            log("first look at the turntable: %d dynamic blocks visible" % n)
        t_obs = now()
        while self.left() > 8 and not rospy.is_shutdown() and self.count < MAXB:
            do_static = 'static' in PHASES and self.static_left > 0 and not (self.rect_wait and self.rect_can_wait())
            banked = [k for k in self.cache if k not in self.stuck_cache]
            t_ready = max(now(), rb.busy_until)
            if BANK:
                free = [k for k in range(len(self.spots)) if k not in self.cache]
                spot = free[0] if (do_static and free and len(self.cache) < BANK_MAX) else None
                c_s = self.static_need() - 1.0
                need = self.static_left * c_s + len(banked) * (c_s + 1.0)
                grab_ok = self.left() > need + 20.0 and (spot is not None or not do_static)
                pln = self.best_dynamic(spot=spot) if ('dynamic' in PHASES and self.omega_ok and grab_ok) else None
                if pln is not None and pln['tg'] <= t_ready + 6.5:
                    choice = 'dynamic'
                elif do_static:
                    choice = 'static'
                elif banked:
                    choice = 'restack'
                elif pln is not None:
                    choice = 'dynamic'
                else:
                    choice = 'observe' if self.left() > 25 else 'stop'
            else:
                pln = self.best_dynamic() if ('dynamic' in PHASES and self.omega_ok and not (STATIC_FIRST and do_static)) else None
                if do_static and self.left() < self.static_left * (self.static_need() - 1.0) + 8:
                    choice = 'static'
                elif pln is not None and pln['tg'] <= t_ready + 6.5:
                    choice = 'dynamic'
                elif do_static:
                    choice = 'static'
                elif pln is not None:
                    choice = 'dynamic'
                else:
                    choice = 'observe'
            if choice == 'stop':
                break
            if choice == 'restack':
                if self.left() < self.static_need():
                    break
                retreat = self.restack_cycle(retreat)
                continue
            if choice == 'static':
                if self.left() < self.static_need():
                    break
                retreat = self.static_cycle(retreat)
            elif choice == 'dynamic':
                after = (1.0 + 3 * self.mv() + 1.2) if rb.pos else (pln['t_hold'] + pln['pl']['m'] + 4.5)
                if self.left() < (pln['tg'] - now()) + after:
                    if do_static and self.left() >= self.static_need():
                        retreat = self.static_cycle(retreat)
                        continue
                    break
                retreat = self.dynamic_cycle(retreat, pln)
            else:
                if 'dynamic' not in PHASES:
                    break
                rb.go(self.exit_wps(retreat, self.q_obs) + [self.q_obs], settle=0.05, tol=0.004)
                retreat = None
                if not self.omega_ok:
                    n = self.measure_omega()
                    if not self.omega_ok:
                        n = self.observe(0.3)
                else:
                    n = self.observe(0.3)
                t_obs = now()
                if now() - getattr(self, 't_waitlog', 0.0) > 5.0:
                    self.t_waitlog = now()
                    log("waiting at the turntable, visible %d omega %.4f" % (n, self.omega))
        if retreat is not None:
            rb.go([retreat], settle=0.1, tol=0.01)


class Tee:
    def __init__(self, path, stream):
        self.f = open(path, "w")
        self.stream = stream

    def write(self, data):
        self.stream.write(data)
        self.f.write(data)
        self.f.flush()

    def flush(self):
        self.stream.flush()
        self.f.flush()


if __name__ == "__main__":
    try:
        team = rospy.get_param("team")
    except KeyError:
        print('Team must be red or blue - make sure you are running final.launch!')
        exit()

    rospy.init_node("team_script")

    arm = ArmController()
    detector = ObjectDetector()

    start_position = np.array([-0.01779206, -0.76012354, 0.01978261, -2.34205014, 0.02984053, 1.54119353, 0.75344866])
    arm.safe_move_to_position(start_position)

    print("\n****************")
    if team == 'blue':
        print("** BLUE TEAM  **")
    else:
        print("**  RED TEAM  **")
    print("****************")
    if not AUTO:
        input("\nWaiting for start... Press ENTER to begin!\n")
    print("Go!\n")

    t_start = time_in_seconds()
    log.t0 = t_start
    try:
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(log_dir, exist_ok=True)
        import time as _time
        sys.stdout = Tee(os.path.join(log_dir, "final_%s_%s.log" % (team, _time.strftime("%m%d_%H%M%S"))), sys.stdout)
    except Exception as ex:
        print("no log file:", ex)
    print("T_START %.3f" % t_start, flush=True)
    print("MOVE %s" % (("safe_move_to_position, safe_move_to_touch for: %s" % (pnp.TOUCH[0] or "nothing")) if POS else "streamed safe_set_joint_positions_velocities"), flush=True)
    print("PROFILE %s team=%s phases=%s rects=%s block=%.4f speed=%s maxb=%d rescan=%s guard_grasp=%s pair_rect=%s rect_ids=%s" % ("SIMULATION" if SIM else "HARDWARE", team, PHASES, RECTS, BLOCK, AVG, MAXB, RESCAN, GUARD_GRASP, pnp.PAIR_RECT[0], sorted(pnp.RECT_IDS)), flush=True)
    warmup()
    log("kinematics ready")
    robot = Robot(arm, detector, vfrac=VFRAC, alim=ALIM, sim=SIM)
    game = Game(robot, team)
    game.t_end = t_start + MATCH
    robot.start()
    try:
        game.run()
    except pnp.ReleaseError as ex:
        log("RELEASE FAILED: %s" % ex)
    finally:
        log("finished: %d placement sequences completed, max track err %.3f, steady error while holding %.4f" % (game.count, robot.max_err, robot.err_hold))
        if robot.pos and robot.moves:
            log("%d blocking moves (%d of them safe_move_to_touch), %.2f s each on average" % (robot.moves, robot.touches, robot.move_time / robot.moves))
        robot.sleep_until(now() + 0.5)
        robot.stop()
