from sit_lmpc.config import load_config
for n in ("bicycle-valuepick","v11-valuepick","v11-react"):
    try:
        c=load_config(f"configs/retry/{n}.yaml");p=c.planner;s=c.simulation
        print(n,"cap",p.safety_speed_cap,"warm",p.warmup.max_speed,p.warmup.controller,"half",p.half_width,"retry",s.retry_speed,"max_laps",s.max_laps,"pick",p.final_pick,"rssm",p.dynamics.rssm,"map",s.map,"samples",p.samples,"plan_log",p.plan_log)
    except Exception as e: print(n,"ERR",e)
