from tbparse import SummaryReader
import matplotlib.pyplot as plt

reader1 = SummaryReader("logs/n1_seed4313382106902442585_2026-05-21_13h4127/")
reader2 = SummaryReader("logs/n2_seed7728106766691180816_2026-05-21_13h49/")
reader3 = SummaryReader("logs/n3_seed4301736697894257091_2026-05-21_13h56/")
reader4 = SummaryReader("logs/n4_seed2561179257434660870_2026-05-21_15h10/")
reader5 = SummaryReader("logs/n5_seed5565831491831661076_2026-05-21_14h47/")
reader6 = SummaryReader("logs/n6_seed57199328140402456_2026-05-21_15h26/")

df1 = reader1.scalars
df2 = reader2.scalars
df3 = reader3.scalars
df4 = reader4.scalars
df5 = reader5.scalars
df6 = reader6.scalars

tag = "reward/train"

tag_df1 = df1[df1["tag"] == tag]

fig, ax = plt.subplots(figsize=(8, 4))

for i, df in enumerate([df1, df2, df3, df4, df5, df6], start=1):
    tag_df = df[df["tag"] == tag]
    y = (tag_df["value"].values + 1) / 2
    ax.plot(tag_df["step"].values, y, label=f"n_target={i}")

ax.set_yticks([0, 1 / 3, 2 / 3, 0.999])
ax.set_yticklabels(["0", "0.9", "0.99", "0.999"])
ax.set_ylim(0, 1.1)

ax.set_xlabel("epoch")
ax.set_ylabel("fidelity")
plt.grid(True)
ax.legend()
plt.show()
