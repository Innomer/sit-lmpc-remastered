"""Runs sit_lmpc.cli.racecar with every LMPPI update slowed by EXTRA_PLAN_DELAY seconds (to mimic the Jetson's planning time
in ROS-sim dry runs). Used by scripts/car_dryrun.sh when EXTRA_PLAN_DELAY is set.
"""
import os, sys, time, runpy
import sit_lmpc.planners.lmppi as lm
delay = float(os.environ.get("EXTRA_PLAN_DELAY", "0"))
original = lm.LMPPI.update
def slow(self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    time.sleep(delay)
    return result
lm.LMPPI.update = slow
sys.argv = ["racecar"] + sys.argv[1:]
runpy.run_module("sit_lmpc.cli.racecar", run_name="__main__")
