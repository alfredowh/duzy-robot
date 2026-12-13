"""Plot the measured response to the left-edge experiment in sc_border.py."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

out = Path(__file__).resolve().parent/"checks/sc_coverage"
with (out/"border.csv").open() as f:
    rows = list(csv.DictReader(f))
fig = plt.figure(figsize=(11,6.1),facecolor="white")
fig.text(.035,.925,"The SC model moves an already aligned plug",fontsize=20,weight="bold",color="#15263a")
fig.text(.035,.866,"Same grasp and tip alignment. Only the left 24 of 256 image columns are exchanged.",fontsize=12,color="#324a60")
colors = ["#af452a","#00766c"]
for i,(case,title) in enumerate([("fixed_1","Fixed board"),("moved_1","Moved board")]):
    img = plt.imread(out/"probe"/(case+"_ideal.png"))
    ax = fig.add_axes([.035+i*.232,.365,.216,.39])
    ax.imshow(img)
    ax.axis("off")
    ax.add_patch(Rectangle((0,0),24,255,fill=False,color="#ffbe37",lw=2))
    ax.set_title(title,fontsize=13,loc="left",weight="bold",color=colors[i])
    ax = fig.add_axes([.035+i*.232,.088,.216,.25])
    ax.imshow(img[150:,:24],aspect="auto",interpolation="nearest")
    ax.axis("off")
fig.text(.035,.043,"Below each crop is its lower left edge, enlarged horizontally.",fontsize=9,color="#324a60")
ax = fig.add_axes([.57,.17,.375,.57])
for j,case in enumerate(["aligned_fixed","aligned_moved"]):
    a = [[float(r["distance"]) for r in rows if r["name"].startswith(case) and int(r["width"])==w] for w in [0,24]]
    y = np.median(a,axis=1)
    ax.plot([0,1],y,marker="o",markersize=9,lw=2.5,color=colors[j])
    for i,val in enumerate(y):
        ax.text(i+(.045 if i else -.045),val+.045,f"{val:.3f} mm",color=colors[j],ha="center",weight="bold",fontsize=11,bbox=dict(facecolor="white",edgecolor="none",pad=1))
ax.set_xticks([0,1],["Original crop","Swapped edge"])
ax.set_xlim(-.25,1.25)
ax.set_ylim(0,.84)
ax.set_title("Median translation requested (mm)",fontsize=13,loc="left",weight="bold")
ax.grid(axis="y",color="#dce4ec")
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6)
fig.text(.57,.063,"10 moved poses paired with one fixed pose. Target motion is zero.",fontsize=9,color="#324a60")
fig.savefig(out/"edge_effect.png",dpi=145)

# Compare the completed trial crops with their nearest training images.
if (out/"coverage.csv").is_file():
    with (out/"coverage.csv").open() as f:
        coverage = {r["trial"]:r for r in csv.DictReader(f)}
    root = out.parents[1]
    fig,axes = plt.subplots(2,3,figsize=(10,7.6))
    for j,key in enumerate(("fixed_1","moved_1")):
        row=coverage[key]
        trial=root/"checks/sc_v4_1797128725/trials"/key
        image=plt.imread(sorted(trial.glob("SC_wrist_*.png"))[-1])
        neighbor=plt.imread(root/"correction_data/v4"/row["nearest_image"])
        for ax in axes[j]:
            ax.axis("off")
        axes[j,0].imshow(image)
        axes[j,1].imshow(neighbor)
        axes[j,2].imshow(np.hstack([image[130:,:32],np.ones((126,2,3)),neighbor[130:,:32]/255]),aspect="auto")
        axes[j,0].set_title(("Fixed board  ·  failed","Moved board  ·  seated")[j],loc="left",weight="bold")
        axes[j,1].set_title(f"Closest training crop  ·  {float(row['ncc']):.3f}",loc="left",weight="bold")
        axes[j,2].set_title("Left edge  ·  trial vs training",loc="left",weight="bold")
    fig.subplots_adjust(left=.035,right=.963,top=.88,bottom=.07,wspace=.12,hspace=.22)
    fig.text(.035,.948,"SC wrist images before descent",weight="bold",fontsize=18)
    fig.text(.035,.027,"Similarity is normalized grayscale correlation over all 256 × 256 pixels. The edge detail is stretched horizontally.",fontsize=10)
    fig.savefig(out/"nearest.png",dpi=140)
