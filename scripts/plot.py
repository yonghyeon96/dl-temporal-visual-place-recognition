"""Redraw the README figure using saved Phase 5 and 6 results."""
from verify import ROOT, rows
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
colors = ["#52647a", "#bd591d", "#00796f"]
for model, label, color in zip(["Base322", "Large322", "SALAD322"],
                               ["DINOv2-B", "DINOv2-L", "SALAD"], colors):
    data = sorted((int(r["L"]), float(r["R1"])) for r in rows(5, "summary")
                  if r["model"] == model and r["panel"] == "global"
                  and r["method"] == "multi" and r["mode"] == "raw")
    left.plot(*zip(*data), color=color, label=label, marker="o", linewidth=2)
left.set(xticks=[5,9,15,21,31], ylim=(30,75), ylabel="Recall@1 (%)", xlabel="Observations per sequence")
left.set_title("Full route  /  1,660 candidates", loc="left", fontweight="bold")
left.legend(frameon=False, ncol=3, fontsize=9, loc="lower right")
conditions = {r["primary"]: float(r["R1"]) for r in rows(6,"condition_primary")
              if r["model"]=="SALAD322" and r["L"]=="31"}
labels = ["Higher motion", "Mixed", "Low light", "Low motion"]
bars = right.barh(labels, [conditions[k.lower()] for k in labels], color="#00796f",height=.58)
right.bar_label(bars,fmt="%.2f%%",padding=4)
right.set(xlim=(0,125),xticks=[0,25,50,75,100],xlabel="Recall@1 (%)")
right.invert_yaxis()
right.set_title("Within blocks  /  SALAD, 31 observations",loc="left",fontweight="bold")
for ax,axis in [(left,"y"),(right,"x")]:
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color="#e1e7eb")
    ax.spines[["top","right","left","bottom"]].set_visible(False)
    ax.tick_params(length=0,pad=6)
fig.savefig(ROOT/"figures"/"results.png",dpi=150)
