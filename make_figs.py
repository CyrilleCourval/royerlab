from pathlib import Path
from tbparse import SummaryReader
import matplotlib.pyplot as plt

style_path = Path(
    r"C:\Users\sircy\Downloads\BEC-group-template-main\BEC-group-template-main\Python plots\Matplotlib style\BEC_pres_ppt.mplstyle"
)
plt.style.use(style_path)

reader1 = SummaryReader(
    r"logs\gkp_label\2026-07-28_09h56_seed4996557082295394939_gamma_0.000_beta_0.300_a=0.0"
)

df1 = reader1.scalars
tag_df1 = df1[df1["tag"] == "reward/train"].sort_values("step").copy()
tag_df1 = tag_df1[tag_df1["step"] <= 3000].copy()
smooth_weight = 0.99

tag_df1["smoothed"] = tag_df1["value"].ewm(alpha=1 - smooth_weight, adjust=False).mean()

plt.plot(tag_df1["step"], tag_df1["value"], alpha=0.25, label="raw")
plt.plot(tag_df1["step"], tag_df1["smoothed"], linewidth=2, label="smoothed")
plt.axhline(0.996, linewidth=1, linestyle="--", label="Helstrom bound = 0.996")
plt.xlabel("epoch")
plt.ylabel("reward")
plt.legend()
plt.tight_layout()
plt.savefig("figures/presentation/reward_no_error.png")
