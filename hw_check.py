import os
import sys
import time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from math import atan2, degrees, pi

import rospy
from core.interfaces import ArmController
from core.interfaces import ObjectDetector
from core.utils import time_in_seconds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kin
from kin import fk_T, ik, warmup
import pnp
import final
from final import Game, Tee, SIM, TABLE_Z, BLOCK

START = np.array([-0.01779206, -0.76012354, 0.01978261, -2.34205014, 0.02984053, 1.54119353, 0.75344866])


def say(*a):
    print(*a, flush=True)


def width(arm):
    return float(np.sum(arm.get_gripper_state()['position']))


def gripper_test(arm):
    say("\n== GRIPPER ==")
    say("width now %.4f, fingers %s" % (width(arm), np.round(arm.get_gripper_state()['position'], 4).tolist()))
    for label, f in (("open", arm.open_gripper), ("close (nothing inside)", arm.close_gripper), ("open", arm.open_gripper)):
        t0 = time_in_seconds()
        w0 = width(arm)
        f()
        t1 = time_in_seconds()
        rospy.sleep(0.5)
        say("%-24s call returned after %.2f s, width %.4f -> %.4f" % (label, t1 - t0, w0, width(arm)))


def look(rb, seconds, n):
    frames = []
    for i in range(n):
        dets, t = rb.detect()
        frames.append((t, dets))
        rospy.sleep(seconds / float(n))
    return frames


def static_test(arm, rb, game):
    say("\n== STATIC PLATFORM ==")
    q_scan = ik(game.scan_pose(game.static_c, 0.50, 0.0), START)
    if q_scan is None:
        say("no scan pose found")
        return
    arm.safe_move_to_position(q_scan)
    rospy.sleep(1.0)
    raw = rb.detector.get_detections()
    say("raw names from get_detections(): %s" % sorted(n for n, _ in raw))
    pair_flag = pnp.PAIR_RECT[0]
    pnp.PAIR_RECT[0] = False
    frames = look(rb, 2.0, 20)
    pnp.PAIR_RECT[0] = pair_flag
    names = sorted({n for _, d in frames for n in d})
    say("%d frames, %d different blocks seen" % (len(frames), len(names)))
    mean = {}
    for n in names:
        P = np.array([d[n][:3, 3] for _, d in frames if n in d])
        T = [d[n] for _, d in frames if n in d][-1]
        m, sd = P.mean(axis=0), P.std(axis=0) * 1e3
        mean[n] = m
        R = T[:3, :3]
        up = int(np.argmax(np.abs(R[2, :])))
        dirs = ["%s:%s" % ("xyz"[i], "up/down" if i == up else "%+.0f deg" % degrees(atan2(R[1, i], R[0, i]))) for i in range(3)]
        say("  %-18s seen %2d/%d  x %.3f y %.3f z %.3f  (%.0f mm above table)  noise %.1f %.1f %.1f mm  axes %s" % (n, len(P), len(frames), m[0], m[1], m[2], (m[2] - TABLE_Z) * 1e3, sd[0], sd[1], sd[2], " ".join(dirs)))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = np.linalg.norm(mean[a][:2] - mean[b][:2])
            if d < 0.08:
                say("  NOTE %s and %s are %.0f mm apart, height difference %.0f mm, direction %+.0f deg" % (a, b, d * 1e3, (mean[b][2] - mean[a][2]) * 1e3, degrees(atan2(mean[b][1] - mean[a][1], mean[b][0] - mean[a][0]))))
    say("expected static platform centre (%.3f, %.3f), block centre height %.3f" % (game.static_c[0], game.static_c[1], TABLE_Z + BLOCK / 2))


def table_test(arm, rb, game):
    say("\n== TURNTABLE ==")
    q_obs = game.obs_config()
    if q_obs is None:
        say("no observation pose found")
        return
    arm.safe_move_to_position(q_obs)
    rospy.sleep(1.0)
    pair_flag = pnp.PAIR_RECT[0]
    pnp.PAIR_RECT[0] = False
    frames = look(rb, 8.0, 40)
    pnp.PAIR_RECT[0] = pair_flag
    c = game.table_c
    names = sorted({n for _, d in frames for n in d})
    say("%d frames, blocks seen: %s" % (len(frames), names))
    rates = []
    for n in names:
        obs = [(t, d[n]) for t, d in frames if n in d]
        if len(obs) < 4:
            say("  %-18s seen only %d times" % (n, len(obs)))
            continue
        t0, T0 = obs[0]
        t1, T1 = obs[-1]
        a0 = atan2(T0[1, 3] - c[1], T0[0, 3] - c[0])
        a1 = atan2(T1[1, 3] - c[1], T1[0, 3] - c[0])
        w = ((a1 - a0 + pi) % (2 * pi) - pi) / max(t1 - t0, 1e-3)
        r = [float(np.linalg.norm(T[:2, 3] - c)) for _, T in obs]
        z = [float(T[2, 3]) for _, T in obs]
        rates.append(w)
        say("  %-18s seen %2d/%d  radius %.3f (spread %.1f mm)  z %.3f  angular rate %+.4f rad/s" % (n, len(obs), len(frames), np.mean(r), np.std(r) * 1e3, np.mean(z), w))
    if rates:
        say("turntable speed (median) %+.4f rad/s, one turn every %.0f s" % (np.median(rates), 2 * pi / max(abs(np.median(rates)), 1e-6)))


def stream_test(arm, rb):
    say("\n== SMALL MOVE (5 cm up, 5 cm down), %s ==" % ("safe_move_to_position" if rb.pos else "streamed"))
    arm.safe_move_to_position(START)
    rospy.sleep(0.5)
    rb.traj = pnp.Traj([pnp.now(), pnp.now() + 0.05], [rb.q(), rb.q()])
    rb.start()
    rospy.sleep(1.0)
    if not rb.pos:
        say("holding still: error %.4f rad" % rb.err_hold)
    T = fk_T(rb.q())
    Tu = T.copy()
    Tu[2, 3] += 0.05
    qu = ik(Tu, rb.q(), center_gain=0.0)
    for label, q in (("up", qu), ("down", START)):
        if q is None:
            continue
        rb.reset_err()
        rb.max_err = 0.0
        t0 = pnp.now()
        tr = rb.go([q], settle=0.3, tol=0.003)
        rospy.sleep(1.0)
        e = np.abs(rb.q() - q)
        say("%-5s planned %.2f s, took %.2f s, largest error while moving %.4f rad, error after stopping %.4f rad (joint %d)" % (label, tr.t1 - t0, pnp.now() - t0 - 1.0, rb.max_err, float(e.max()), int(e.argmax()) + 1))
    rb.stop()
    rospy.sleep(0.3)


if __name__ == "__main__":
    team = rospy.get_param("team")
    rospy.init_node("team_script")
    arm = ArmController()
    detector = ObjectDetector()
    arm.safe_move_to_position(START)
    what = [a for a in sys.argv[1:]] or ["gripper", "static", "stream"]
    input("\nhw_check %s: press ENTER to start\n" % what)
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(log_dir, "hw_check_%s_%s.log" % (team, time.strftime("%m%d_%H%M%S"))), sys.stdout)
    pnp.log.t0 = time_in_seconds()
    say("team %s, %s, numba %s" % (team, "SIMULATION" if SIM else "HARDWARE", kin.HAVE_NUMBA))
    t0 = time.time()
    warmup()
    say("kinematics warm-up took %.2f s" % (time.time() - t0))
    say("camera in end-effector frame:\n%s" % np.round(detector.get_H_ee_camera(), 4))
    say("joints now %s" % np.round(arm.get_positions(), 3).tolist())
    rb = pnp.Robot(arm, detector, vfrac=final.VFRAC, alim=final.ALIM, sim=SIM)
    game = Game(rb, team)
    if "gripper" in what:
        gripper_test(arm)
    if "static" in what:
        static_test(arm, rb, game)
    if "table" in what:
        table_test(arm, rb, game)
    if "stream" in what:
        stream_test(arm, rb)
    arm.safe_move_to_position(START)
    say("\ndone, log saved in the logs folder")
