import sys, runpy
import sit_lmpc.planners.lmppi as lm
from sit_lmpc.planners.safe_set import SafeSetEmpty
original, calls = lm.LMPPI.update, {"n": 0}
def forced(self, cartesian, frenet, snapshot, safe_set, *args, **kwargs):
    if len(getattr(safe_set, "frenet", [])) and "runner" in sys._getframe(1).f_globals["__name__"] and sys._getframe(1).f_code.co_name == "_run" and "index" in sys._getframe(1).f_locals:
        calls["n"] += 1
        if calls["n"] == 25:
            raise SafeSetEmpty("forced for the test")
    return original(self, cartesian, frenet, snapshot, safe_set, *args, **kwargs)
lm.LMPPI.update = forced
sys.argv = ["racecar"] + sys.argv[1:]
runpy.run_module("sit_lmpc.cli.racecar", run_name="__main__")
