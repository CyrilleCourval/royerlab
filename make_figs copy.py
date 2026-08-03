import re
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt

try:
    from tbparse import SummaryReader

    use_tbparse = True
except Exception:
    use_tbparse = False

try:
    import tensorboard
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except Exception:
    EventAccumulator = None

style_path = Path(
    r"C:\Users\sircy\Downloads\BEC-group-template-main\BEC-group-template-main\Python plots\Matplotlib style\BEC_pres_ppt.mplstyle"
)
plt.style.use(style_path)

root = Path(r"logs\gkp_label")
pattern = re.compile(r"gamma_([\d.]+)_beta_([\d.]+)_a=([\d.]+)")
timestamp_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}h\d{2})")
max_step = 3000
start_cutoff = datetime.strptime("2026-07-30_11h48", "%Y-%m-%d_%Hh%M")

records = []
skipped = []
for run_dir in sorted(root.iterdir()):
    if not run_dir.is_dir():
        continue

    ts_match = timestamp_pattern.match(run_dir.name)
    if ts_match is None:
        continue
    run_ts = datetime.strptime(ts_match.group(1), "%Y-%m-%d_%Hh%M")
    if run_ts < start_cutoff:
        continue

    m = pattern.search(run_dir.name)
    if m is None:
        continue
    gamma, beta, a_disp = map(float, m.groups())

    values = None
    if use_tbparse:
        try:
            df = SummaryReader(str(run_dir)).scalars
            tag_df = df[
                (df["tag"] == "reward/train") & (df["step"] <= max_step)
            ].sort_values("step")
            if not tag_df.empty:
                values = tag_df["value"].to_numpy()
        except Exception:
            values = None

    if values is None and EventAccumulator is not None:
        try:
            ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
            ea.Reload()
            scalars = ea.Scalars("reward/train")
            values = [s.value for s in scalars if s.step <= max_step]
        except Exception:
            values = None

    if values is None or len(values) == 0:
        skipped.append(run_dir.name)
        continue

    config_path = run_dir / "config.json"
    if not config_path.exists():
        skipped.append(run_dir.name)
        continue
    with open(config_path, "r") as f:
        config = json.load(f)

    records.append(
        {
            "run": run_dir.name,
            "timestamp": run_ts,
            "gamma": gamma,
            "beta": beta,
            "a_disp": a_disp,
            "final_reward": float(values[-1]),
            "helstrom_bound": float(config["helstrom_bound"]),
        }
    )

results = pd.DataFrame(records)
results = results.sort_values(["a_disp", "final_reward"], ascending=[True, False])
results = results.groupby("a_disp", group_keys=False).head(3).copy()

agg = results.groupby("a_disp", as_index=False).agg(
    final_reward=("final_reward", "mean"),
    helstrom_bound=("helstrom_bound", "mean"),
)

fig, ax = plt.subplots()
ax.scatter(agg["a_disp"], agg["final_reward"], s=50, label="Final reward mean")
ax.scatter(
    agg["a_disp"], agg["helstrom_bound"], s=50, marker="x", label="Helstrom bound"
)
ax.set_xlabel("a")
ax.set_ylabel("reward")
fig.tight_layout()
fig.savefig("figures/presentation/reward_vs_a_disp.png")
