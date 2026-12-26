"""Draw the README chart from the notebook's test results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INK, MUTED = "#191919", "#666666"

df = pd.read_csv(ROOT / "results" / "f1_by_topic.csv")
plt.rcParams.update({"font.size": 11, "text.color": INK})
fig, ax = plt.subplots(figsize=(9, 4.8))
fig.subplots_adjust(left=0.33, right=0.94, top=0.8, bottom=0.09)
ax.barh(df["topic"], df["f1"], color="#257de0", height=0.62)
for i, v in enumerate(df["f1"]):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center")
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xticks([])
ax.tick_params(length=0, labelcolor=INK)
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color("#e4e4e4")
fig.text(0.02, 0.96, "Every topic scored 0.87 or higher", fontsize=15, fontweight="bold", va="top")
fig.text(0.02, 0.885, "F1 score by topic on 1,773 unseen petitions, where 1.0 is perfect", color=MUTED, va="top")
fig.text(0.02, 0.02, "Source: test results in the original notebook", fontsize=9, color=MUTED)
(ROOT / "charts").mkdir(exist_ok=True)
fig.savefig(ROOT / "charts" / "f1_by_topic.png", dpi=160, facecolor="white")
