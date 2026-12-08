import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kin

t = time.time()
kin.warmup()
print("numba available: %s, first call took %.1f s" % (kin.HAVE_NUMBA, time.time() - t))
t = time.time()
kin.warmup()
print("second call took %.2f s (this is what a match run will see)" % (time.time() - t))
