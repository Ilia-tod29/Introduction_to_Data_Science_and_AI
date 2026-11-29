"""
Distribution, K-means and DBSCAN clustering of protein main-chain angles (phi, psi)

Run:    python assignment_3.py          (in PyCharm: right-click the file > Run)
        data_assignment3.csv must be in the same folder as this script.
Needs:  pandas, numpy, matplotlib, scikit-learn
Output: figure1..figure11 PNG files saved in the figures/ folder (not shown on screen)
        + a results summary printed at the end.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                          # save figures to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score


# ============================================================================
# SETTINGS
# ============================================================================
HERE = os.path.dirname(os.path.abspath(__file__))     # the script's own folder
CSV_PATH = os.path.join(HERE, "data_assignment3.csv")

K_RANGE = range(2, 11)          # values of K tried in part 2a and 2c
K_GRID = range(2, 8)            # values of K drawn side by side in figure 4
K_CHOSEN = 3                    # the K we suggest (motivated in the report)
SEED = 0                        # fixed random seed, so every run gives the same result
N_INIT = 10                     # K-means is restarted 10 times from different centres,
                                # the best run is kept (protects against bad local minima)
SIL_SAMPLE = 8000               # silhouette is computed on a random sample of 8000 points
                                # (all 29,369 points would need ~860 million distances)

# Colours: one fixed colour per cluster (largest cluster first), never reused
CLUSTER_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
# Single-hue blue scale for the 2D histogram (light = few points, dark = many)
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
GREY = "#b8b7b2"

# The three well-known regions of the Ramachandran plot (used for labels only)
REGION_COLOUR = {"beta-sheet": CLUSTER_COLOURS[0],
                 "alpha-helix": CLUSTER_COLOURS[1],
                 "left-handed helix": CLUSTER_COLOURS[2]}
REGION_LABEL = {"beta-sheet": "β-sheet",
                "alpha-helix": "α-helix",
                "left-handed helix": "left-handed helix"}


def savefig(fig, name):
    """Save a figure as PNG in the figures/ folder and close it."""
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", name), dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def style_rama(ax, title):
    """Common look for every phi/psi plot: full -180..180 range, square, same ticks."""
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_aspect("equal")
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-180, 181, 60))
    ax.axhline(0, color="#52514e", lw=0.6, zorder=0)
    ax.axvline(0, color="#52514e", lw=0.6, zorder=0)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel("φ (phi), degrees")
    ax.set_ylabel("ψ (psi), degrees")
    ax.set_title(title)


def label_regions(ax):
    """Write the names of the three known regions next to them (with a pointer)."""
    for text, xy, xytext in [("β-sheet", (-115, 140), (-40, 150)),
                             ("α-helix", (-65, -40), (5, -95)),
                             ("left-handed\nhelix", (60, 40), (110, 105))]:
        ax.annotate(text, xy=xy, xytext=xytext, fontsize=9, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="#0b0b0b", lw=0.8))


# ============================================================================
# 1. Load the data                                                [part 1]
#    Each row is one amino acid residue: its type, position, chain and the
#    two angles phi and psi (degrees, from -180 to 180).
# ============================================================================
df = pd.read_csv(CSV_PATH)
phi = df["phi"].to_numpy(float)
psi = df["psi"].to_numpy(float)
X = np.column_stack([phi, psi])                 # the data that is clustered in part 2a
n_missing = int(df[["phi", "psi"]].isna().sum().sum())


# ============================================================================
# 2. Figure 1: scatter plot, default vs improved                  [part 1a]
#    Left: matplotlib defaults. With ~29,000 points the big solid dots cover
#    each other and the dense areas become one blob.
#    Right: small, semi-transparent points (dense areas look darker), the full
#    -180..180 range on both axes, equal scales, and the known regions named.
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].scatter(phi, psi)                       # default settings
axes[0].set(xlabel="phi", ylabel="psi", title="(a) Default scatter plot")

axes[1].scatter(phi, psi, s=2, alpha=0.15, color=CLUSTER_COLOURS[0], lw=0, rasterized=True)
style_rama(axes[1], "(b) Improved scatter plot")
label_regions(axes[1])

fig.suptitle(f"Figure 1: Scatter plot of phi and psi ({len(df):,} residues)")
savefig(fig, "figure1_scatter_plot.png")


# ============================================================================
# 3. Figure 2: 2D histogram, linear vs logarithmic colour scale   [part 1b]
#    The plane is cut into 5 x 5 degree squares (72 x 72 bins); the colour
#    shows how many residues fall in each square. Empty squares stay white.
#    Linear scale: only the two densest peaks are visible.
#    Log scale: also shows the rarer, but real, regions.
# ============================================================================
BINS = np.arange(-180, 181, 5)
counts, _, _ = np.histogram2d(phi, psi, bins=[BINS, BINS])

fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
_, _, _, im = axes[0].hist2d(phi, psi, bins=[BINS, BINS], cmap=BLUES, cmin=1)
fig.colorbar(im, ax=axes[0], shrink=0.8, label="Residues per 5° × 5° bin")
style_rama(axes[0], "(a) Linear colour scale")

_, _, _, im = axes[1].hist2d(phi, psi, bins=[BINS, BINS], cmap=BLUES, cmin=1,
                             norm=LogNorm(vmin=1, vmax=counts.max()))
fig.colorbar(im, ax=axes[1], shrink=0.8, label="Residues per 5° × 5° bin (log scale)")
style_rama(axes[1], "(b) Logarithmic colour scale")
label_regions(axes[1])

fig.suptitle("Figure 2: 2D histogram of phi and psi")
savefig(fig, "figure2_2d_histogram.png")


# ============================================================================
# 4. K-means helpers                                              [parts 2a-2c]
# ============================================================================
def run_kmeans(features, k, seed=SEED):
    """K-means with N_INIT restarts. Labels are renumbered so that 0 is the
    largest cluster, 1 the next, and so on (keeps colours consistent)."""
    km = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(features)
    order = np.argsort(-np.bincount(km.labels_))           # biggest cluster first
    new_label = np.empty(k, int)
    new_label[order] = np.arange(k)
    return new_label[km.labels_], km.inertia_


def centres_in_degrees(labels, circular=False):
    """Centre of each cluster as (phi, psi) in degrees.
    circular=False: ordinary mean (what plain K-means uses as its centre).
    circular=True:  circular mean (average of cos and sin, then atan2), correct
                    for clusters that cross the +-180 edge (part 2c)."""
    out = []
    for c in range(labels.max() + 1):
        pts = X[labels == c]
        if circular:
            a = np.radians(pts)
            out.append(np.degrees(np.arctan2(np.sin(a).mean(0), np.cos(a).mean(0))))
        else:
            out.append(pts.mean(0))
    return np.array(out)


def region_name(centre):
    """Name a cluster by where its centre lies (standard Ramachandran regions):
    phi > 0 -> left-handed helix; phi < 0 and psi > 50 -> beta-sheet; else alpha-helix."""
    c_phi, c_psi = centre
    if c_phi > 0:
        return "left-handed helix"
    return "beta-sheet" if c_psi > 50 else "alpha-helix"


def try_all_k(features):
    """Run K-means for every K in K_RANGE; return a table with SSE and silhouette."""
    rows = []
    for k in K_RANGE:
        labels, sse = run_kmeans(features, k)
        sil = silhouette_score(features, labels, sample_size=SIL_SAMPLE, random_state=SEED)
        rows.append({"K": k, "SSE": sse, "silhouette": sil, "labels": labels})
    return pd.DataFrame(rows)


def plot_choose_k(table, fig_title, sse_unit, filename, sse_scale=1.0):
    """Elbow plot (SSE vs K) and silhouette vs K side by side; chosen K marked.
    sse_scale divides the SSE for readable axis numbers (e.g. 1e6 = millions)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, values, ylabel in [
            (axes[0], table["SSE"] / sse_scale, f"Sum of squared distances ({sse_unit})"),
            (axes[1], table["silhouette"], "Mean silhouette coefficient")]:
        ax.plot(table["K"], values, "-o", color=CLUSTER_COLOURS[0], lw=2, ms=6)
        chosen = values[table["K"] == K_CHOSEN].iloc[0]
        ax.plot(K_CHOSEN, chosen, "o", ms=13, mfc="none", mec="#0b0b0b", mew=1.5)
        ax.annotate(f"K = {K_CHOSEN}", (K_CHOSEN, chosen),
                    textcoords="offset points", xytext=(12, 8))
        ax.set(xlabel="Number of clusters K", ylabel=ylabel, xticks=list(K_RANGE))
        ax.margins(y=0.15)                          # room for the label under the title
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_title("(a) Elbow method: lower is tighter")
    axes[1].set_title("(b) Silhouette: higher is better separated")
    fig.suptitle(fig_title)
    savefig(fig, filename)


def plot_clusters(ax, labels, title, names=None, circular=False):
    """Scatter plot coloured by cluster, with each cluster centre marked."""
    centres = centres_in_degrees(labels, circular)
    for c in range(labels.max() + 1):
        m = labels == c
        colour = REGION_COLOUR[names[c]] if names else CLUSTER_COLOURS[c]
        lab = f"{REGION_LABEL[names[c]]} ({m.sum():,})" if names else None
        ax.scatter(phi[m], psi[m], s=2, alpha=0.3, color=colour, lw=0, rasterized=True)
        if lab:                                             # bigger marker for the legend
            ax.scatter([], [], s=40, color=colour, label=lab)
    ax.scatter(centres[:, 0], centres[:, 1], marker="X", s=110, color="#0b0b0b",
               edgecolor="white", lw=1.2, zorder=5, label="Cluster centre" if names else None)
    style_rama(ax, title)
    if names:                                        # legend under the plot, not on the data
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9,
                  frameon=False)


# ============================================================================
# 5. K-means on the angles as they are, K = 2..10                 [part 2a]
#    phi and psi have the same unit (degrees) and the same range, so no
#    scaling is needed. Two scores help choose K:
#    - SSE (elbow method): sum of squared distances from each point to its
#      cluster centre; look for the K after which it stops falling quickly.
#    - Silhouette: for each point, (b - a) / max(a, b), where a = mean distance
#      to its own cluster and b = mean distance to the nearest other cluster.
#      Close to 1 = clearly in the right cluster; close to 0 = on a border.
# ============================================================================
plain = try_all_k(X)
plot_choose_k(plain, "Figure 3: Choosing K for K-means on the raw angles",
              "million degrees²", "figure3_choose_k.png", sse_scale=1e6)

# Figure 4: what the clusters look like for K = 2..7
fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for ax, k in zip(axes.ravel(), K_GRID):
    labels_k = plain.loc[plain["K"] == k, "labels"].iloc[0]
    plot_clusters(ax, labels_k, f"K = {k}" + ("  (suggested)" if k == K_CHOSEN else ""))
fig.suptitle("Figure 4: K-means clusters for different values of K (black X = cluster centre)")
savefig(fig, "figure4_kmeans_k2_to_k7.png")


# ============================================================================
# 6. The chosen K: are the clusters reasonable?                   [part 2b]
#    Checks: (1) centres vs the known regions, (2) share of glycine (GLY) in
#    each cluster - glycine has no side chain, so it is the residue that most
#    often has phi > 0, (3) stability: same clusters from other random seeds?
# ============================================================================
labels_plain = plain.loc[plain["K"] == K_CHOSEN, "labels"].iloc[0]
centres_plain = centres_in_degrees(labels_plain)
names_plain = [region_name(c) for c in centres_plain]

fig, ax = plt.subplots(figsize=(7, 7.6))
plot_clusters(ax, labels_plain, f"Figure 5: K-means clusters, K = {K_CHOSEN} (raw angles)",
              names_plain)
savefig(fig, "figure5_kmeans_k3.png")

is_gly = (df["residue name"] == "GLY").to_numpy()


def cluster_table(labels, names, circular=False):
    """Size, centre and glycine share of each cluster."""
    centres = centres_in_degrees(labels, circular)
    rows = []
    for c, name in enumerate(names):
        m = labels == c
        rows.append({"cluster": name, "residues": int(m.sum()),
                     "share_%": round(100 * m.mean(), 1),
                     "centre_phi": round(centres[c, 0]), "centre_psi": round(centres[c, 1]),
                     "GLY_share_%": round(100 * is_gly[m].mean(), 1)})
    return pd.DataFrame(rows)


def stability(features):
    """Run K-means again with 5 other seeds; adjusted Rand index (ARI) with the
    first run: 1.0 = exactly the same grouping."""
    ref, _ = run_kmeans(features, K_CHOSEN, seed=SEED)
    return min(adjusted_rand_score(ref, run_kmeans(features, K_CHOSEN, seed=s)[0])
               for s in range(SEED + 1, SEED + 6))


table_plain = cluster_table(labels_plain, names_plain)
ari_plain = stability(X)


# ============================================================================
# 7. Wrap-around (torus) version                                  [part 2c]
#    phi = 180 and phi = -180 are the same angle (same for psi), but plain
#    K-means sees them as 360 degrees apart. Fix: replace each angle by the
#    point (cos, sin) on a circle, so every residue becomes
#        [cos(phi), sin(phi), cos(psi), sin(psi)].
#    Two angles that are close on the circle are now close in this space, also
#    across the +-180 edge. K-means is then run on these 4 numbers, and the
#    centres are converted back to degrees with the circular mean.
# ============================================================================
rad = np.radians(X)
X_torus = np.column_stack([np.cos(rad[:, 0]), np.sin(rad[:, 0]),
                           np.cos(rad[:, 1]), np.sin(rad[:, 1])])

torus = try_all_k(X_torus)
plot_choose_k(torus, "Figure 6: Choosing K for K-means with wrap-around (cos/sin features)",
              "unitless", "figure6_choose_k_wraparound.png")

labels_torus = torus.loc[torus["K"] == K_CHOSEN, "labels"].iloc[0]
names_torus = [region_name(c) for c in centres_in_degrees(labels_torus, circular=True)]
table_torus = cluster_table(labels_torus, names_torus, circular=True)
ari_torus = stability(X_torus)

# Which residues change cluster when the wrap-around is taken into account?
region_plain = np.array(names_plain)[labels_plain]
region_torus = np.array(names_torus)[labels_torus]
changed = region_plain != region_torus
moves = pd.crosstab(pd.Series(region_plain, name="raw angles"),
                    pd.Series(region_torus, name="wrap-around"))
near_bottom = psi < -120                       # beta region continues here from the top
near_right = phi > 150                         # beta region continues here from the left

# Figure 7: raw vs wrap-around, and the residues that moved
fig, axes = plt.subplots(1, 3, figsize=(17, 6.8))
plot_clusters(axes[0], labels_plain, "(a) Raw angles", names_plain)
plot_clusters(axes[1], labels_torus, "(b) With wrap-around", names_torus, circular=True)
axes[2].scatter(phi, psi, s=2, alpha=0.15, color=GREY, lw=0, rasterized=True)
for name in REGION_COLOUR:
    m = changed & (region_torus == name)
    if m.any():
        axes[2].scatter(phi[m], psi[m], s=6, color=REGION_COLOUR[name], lw=0, rasterized=True)
        axes[2].scatter([], [], s=40, color=REGION_COLOUR[name],
                        label=f"now {REGION_LABEL[name]} ({m.sum():,})")
style_rama(axes[2], f"(c) Residues that changed cluster ({changed.sum():,})")
axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9,
               frameon=False)
fig.suptitle(f"Figure 7: K-means with K = {K_CHOSEN}, without and with wrap-around")
savefig(fig, "figure7_raw_vs_wraparound.png")


# ============================================================================
# 8. Results summary                                    [parts 1a, 1b, 2a, 2b, 2c]
# ============================================================================
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
line = "=" * 74

print("\n" + line)
print("RESULTS SUMMARY")
print(line)

print("\n[1  DATA]")
print(f"Residues: {len(df):,} | residue types: {df['residue name'].nunique()} "
      f"| missing phi/psi values: {n_missing}")
print(f"phi range: {phi.min():.0f} to {phi.max():.0f} | psi range: {psi.min():.0f} to {psi.max():.0f}")
print(f"Residues with phi > 0: {np.sum(phi > 0):,} ({100 * np.mean(phi > 0):.1f}%)")

print("\n[1b  2D HISTOGRAM, 5 x 5 degree bins]")
print(f"Non-empty bins: {int((counts > 0).sum()):,} of {counts.size:,} | "
      f"max residues in one bin: {int(counts.max())}")
i, j = np.unravel_index(counts.argmax(), counts.shape)
print(f"Densest bin: phi {BINS[i]:.0f}..{BINS[i + 1]:.0f}, psi {BINS[j]:.0f}..{BINS[j + 1]:.0f}")

print("\n[2a  K-MEANS ON RAW ANGLES: SSE AND SILHOUETTE]")
print(plain[["K", "SSE", "silhouette"]].round({"SSE": 0, "silhouette": 3}).to_string(index=False))
print("Drop in SSE when K grows by 1 (%):",
      {int(k): round(100 * (1 - b / a), 1)
       for k, a, b in zip(plain["K"][1:], plain["SSE"][:-1], plain["SSE"][1:])})

print(f"\n[2b  CHOSEN K = {K_CHOSEN}, RAW ANGLES]")
print(table_plain.to_string(index=False))
print(f"GLY share in the whole data set: {100 * is_gly.mean():.1f}%")
print(f"Share of all GLY that is in the left-handed cluster: "
      f"{100 * is_gly[region_plain == 'left-handed helix'].sum() / is_gly.sum():.1f}%")
print(f"Stability, lowest ARI over 5 other seeds: {ari_plain:.3f}")

print("\n[2c  WRAP-AROUND: SSE AND SILHOUETTE]")
print(torus[["K", "SSE", "silhouette"]].round({"SSE": 1, "silhouette": 3}).to_string(index=False))
print(f"\n[2c  CHOSEN K = {K_CHOSEN}, WRAP-AROUND]")
print(table_torus.to_string(index=False))
print(f"Stability, lowest ARI over 5 other seeds: {ari_torus:.3f}")
print(f"\nResidues that change cluster: {changed.sum():,} ({100 * changed.mean():.1f}%)")
print("From (rows, raw angles) to (columns, wrap-around):")
print(moves.to_string())
print(f"Bottom edge (psi < -120): {near_bottom.sum():,} residues | raw angles: "
      f"{pd.Series(region_plain[near_bottom]).value_counts().to_dict()} | wrap-around: "
      f"{pd.Series(region_torus[near_bottom]).value_counts().to_dict()}")
print(f"Right edge (phi > 150):   {near_right.sum():,} residues | raw angles: "
      f"{pd.Series(region_plain[near_right]).value_counts().to_dict()} | wrap-around: "
      f"{pd.Series(region_torus[near_right]).value_counts().to_dict()}")

print("\nFigures saved in", os.path.join(HERE, "figures"))
for f in ["figure1_scatter_plot.png", "figure2_2d_histogram.png", "figure3_choose_k.png",
          "figure4_kmeans_k2_to_k7.png", "figure5_kmeans_k3.png",
          "figure6_choose_k_wraparound.png", "figure7_raw_vs_wraparound.png"]:
    print("  ", f)
print(line)


# ============================================================================
# 9. DBSCAN: choice of the two parameters                         [part 3a]
#    DBSCAN needs no K. A point is a "core point" if at least MIN_SAMPLES
#    points (itself included) lie within distance EPS of it. Core points that
#    are within EPS of each other form one cluster; points that are not within
#    EPS of any core point are outliers (label -1).
#    It is run on the cos/sin features of part 2c, so the wrap-around at +-180
#    is handled. For small distances, a distance in that space is the angle in
#    radians, so EPS = 0.2 is about 11.5 degrees.
# ============================================================================
EPS = 0.2                       # neighbourhood radius (cos/sin space, ~11.5 degrees)
MIN_SAMPLES = 100               # points needed inside EPS to be a core point
PRO_MIN_SAMPLES = 10            # part 4: PRO has 18x fewer points, so a lower threshold
EPS_GRID = [0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
MIN_SAMPLES_GRID = [5, 10, 50, 100]
OUTLIER_COLOUR = "#0b0b0b"


def run_dbscan(features, eps, min_samples):
    """DBSCAN labels, renumbered so that 0 is the largest cluster; -1 = outlier."""
    raw = DBSCAN(eps=eps, min_samples=min_samples).fit(features).labels_
    labels = raw.copy()
    if raw.max() >= 0:
        order = np.argsort(-np.bincount(raw[raw >= 0]))    # biggest cluster first
        new_label = np.empty(len(order), int)
        new_label[order] = np.arange(len(order))
        labels[raw >= 0] = new_label[raw[raw >= 0]]
    return labels


def sweep(features, min_samples_grid):
    """Number of clusters and outliers for every (min_samples, eps) combination."""
    rows = []
    for ms in min_samples_grid:
        for eps in EPS_GRID:
            lab = run_dbscan(features, eps, ms)
            rows.append({"min_samples": ms, "eps": eps, "clusters": lab.max() + 1,
                         "outliers": int((lab == -1).sum()),
                         "outliers_%": round(100 * (lab == -1).mean(), 1),
                         "largest_clusters": np.bincount(lab[lab >= 0])[:4].tolist()})
    return pd.DataFrame(rows)


# Distance from every point to its MIN_SAMPLES-th nearest point (itself counted,
# as DBSCAN does): a point is a core point exactly when this distance <= EPS.
kdist = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X_torus).kneighbors(X_torus)[0][:, -1]
# If the points were spread evenly over the whole plot, this many would fall in one EPS-circle
uniform_in_eps = len(df) * np.pi * np.degrees(EPS) ** 2 / 360 ** 2
sweep_all = sweep(X_torus, MIN_SAMPLES_GRID)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
axes[0].plot(np.sort(kdist), color=CLUSTER_COLOURS[0], lw=2)
axes[0].axhline(EPS, color=OUTLIER_COLOUR, lw=1, ls="--")
axes[0].annotate(f"eps = {EPS}  ({100 * np.mean(kdist <= EPS):.1f}% of points are core points)",
                 (0, EPS), textcoords="offset points", xytext=(6, 6))
axes[0].set(xlabel="Residues, sorted by distance",
            ylabel=f"Distance to the {MIN_SAMPLES}th nearest point",
            title=f"(a) k-distance plot, k = min_samples = {MIN_SAMPLES}")
for ms, colour in zip(MIN_SAMPLES_GRID, CLUSTER_COLOURS[3:]):
    part = sweep_all[sweep_all["min_samples"] == ms]
    axes[1].plot(part["eps"], part["clusters"], "-o", color=colour, lw=2, ms=6,
                 label=f"min_samples = {ms}")
axes[1].plot(EPS, 3, "o", ms=14, mfc="none", mec=OUTLIER_COLOUR, mew=1.5)
axes[1].set_yscale("log")
axes[1].set_yticks([1, 2, 3, 5, 10, 20, 50, 100], labels=[1, 2, 3, 5, 10, 20, 50, 100])
axes[1].set(xlabel="eps", ylabel="Number of clusters (log scale)", xticks=EPS_GRID,
            title="(b) Number of clusters found (circle = chosen)")
axes[1].legend(frameon=False, fontsize=9)
for ax in axes:
    ax.grid(alpha=0.25, lw=0.5)
fig.suptitle("Figure 8: Choosing eps and min_samples for DBSCAN")
savefig(fig, "figure8_dbscan_parameters.png")


# ============================================================================
# 10. DBSCAN on all residues, compared with K-means          [parts 3a, 3b, 3c]
# ============================================================================
def plot_dbscan(ax, labels, title):
    """plot_clusters + the outliers in black. Returns the region name of each cluster.
    Residues with a label below -1 (not part of the clustered subset) are not drawn."""
    names = [region_name(c) for c in centres_in_degrees(labels, circular=True)]
    assert len(set(names)) == len(names), "two clusters in one region: colours would repeat"
    plot_clusters(ax, labels, title, names, circular=True)
    out = labels == -1
    ax.scatter(phi[out], psi[out], s=4, color=OUTLIER_COLOUR, lw=0, rasterized=True)
    ax.scatter([], [], s=40, color=OUTLIER_COLOUR, label=f"Outliers ({out.sum():,})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9,
              frameon=False)
    return names


labels_db = run_dbscan(X_torus, EPS, MIN_SAMPLES)
assert not (labels_db[kdist <= EPS] == -1).any()      # self-check: a core point is never an outlier
is_outlier = labels_db == -1

# Figure 9: K-means (wrap-around) next to DBSCAN, outliers highlighted
fig, axes = plt.subplots(1, 2, figsize=(13, 7.4))
plot_clusters(axes[0], labels_torus, f"(a) K-means, K = {K_CHOSEN} (wrap-around)",
              names_torus, circular=True)
names_db = plot_dbscan(axes[1], labels_db, f"(b) DBSCAN, eps = {EPS}, min_samples = {MIN_SAMPLES}")
fig.suptitle("Figure 9: Clusters found by K-means and by DBSCAN (black = DBSCAN outliers)")
savefig(fig, "figure9_dbscan_clusters.png")

table_db = cluster_table(labels_db, names_db, circular=True)
region_db = np.array(names_db + ["outlier"])[labels_db]            # label -1 -> "outlier"
kmeans_vs_dbscan = pd.crosstab(pd.Series(region_torus, name="K-means (wrap-around)"),
                               pd.Series(region_db, name="DBSCAN"))
ari_db = adjusted_rand_score(labels_torus[~is_outlier], labels_db[~is_outlier])

# Figure 10: which residue types are the outliers?                 [part 3c]
# Counts favour the common residue types, so the share of each type is shown too.
outlier_count = df["residue name"][is_outlier].value_counts()
outlier_share = (100 * outlier_count / df["residue name"].value_counts()).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, values, ylabel, fmt in [
        (axes[0], outlier_count, "Number of outliers", "{:.0f}"),
        (axes[1], outlier_share, "Outliers, % of all residues of that type", "{:.1f}")]:
    bars = ax.bar(values.index, values.values, color=CLUSTER_COLOURS[0])
    ax.bar_label(bars, labels=[fmt.format(v) for v in values.values], fontsize=7, padding=2)
    ax.set(xlabel="Amino acid residue type", ylabel=ylabel)
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.margins(y=0.1)
axes[0].set_title("(a) Number of outliers per residue type")
axes[1].set_title("(b) Share of each residue type that is an outlier")
fig.suptitle(f"Figure 10: DBSCAN outliers by residue type ({is_outlier.sum():,} outliers in total)")
savefig(fig, "figure10_outliers_by_residue.png")


# ============================================================================
# 11. DBSCAN on proline (PRO) only                                [part 4]
#     Proline's side chain is a ring that is bonded back to the main chain, so
#     its phi angle can hardly rotate. With only 1,596 residues the threshold
#     of part 3 is too strict, so min_samples is lowered; eps stays the same.
# ============================================================================
is_pro = (df["residue name"] == "PRO").to_numpy()


def pro_labels(min_samples):
    """DBSCAN on the PRO residues only; all other residues get the label -2."""
    labels = np.full(len(df), -2)
    labels[is_pro] = run_dbscan(X_torus[is_pro], EPS, min_samples)
    return labels


labels_pro_q3 = pro_labels(MIN_SAMPLES)             # same parameters as part 3
labels_pro = pro_labels(PRO_MIN_SAMPLES)            # adjusted
sweep_pro = sweep(X_torus[is_pro], [5, 10, 20, 30])

fig, axes = plt.subplots(1, 2, figsize=(13, 7.4))
plot_dbscan(axes[0], labels_db, f"(a) All residue types, min_samples = {MIN_SAMPLES}")
axes[1].scatter(phi, psi, s=2, alpha=0.15, color=GREY, lw=0, rasterized=True)
names_pro = plot_dbscan(axes[1], labels_pro,
                        f"(b) PRO only, min_samples = {PRO_MIN_SAMPLES} (grey = all other residues)")
fig.suptitle(f"Figure 11: DBSCAN clusters for all residues and for PRO only (eps = {EPS})")
savefig(fig, "figure11_dbscan_pro.png")

centres_pro = centres_in_degrees(labels_pro, circular=True)
region_pro = np.array(names_pro + ["outlier"])[labels_pro[is_pro]]
pro_general_vs_own = pd.crosstab(pd.Series(region_db[is_pro], name="general clusters (part 3)"),
                                 pd.Series(region_pro, name="PRO-only clusters"))


# ============================================================================
# 12. Results summary                                      [parts 3a, 3b, 3c, 4]
# ============================================================================
print("\n" + line)
print("RESULTS SUMMARY, DBSCAN")
print(line)

print(f"\n[3a  PARAMETERS: eps = {EPS} (about {np.degrees(EPS):.1f} degrees), "
      f"min_samples = {MIN_SAMPLES}]")
print(f"Points expected in one eps-circle if the data were spread evenly: {uniform_in_eps:.0f}")
print(f"Core points: {np.sum(kdist <= EPS):,} ({100 * np.mean(kdist <= EPS):.1f}%)")
print("Other parameter values (all residues):")
print(sweep_all.to_string(index=False))

print("\n[3a/3b  DBSCAN CLUSTERS, ALL RESIDUES]")
print(table_db.to_string(index=False))
print("\nK-means with wrap-around (rows) against DBSCAN (columns):")
print(kmeans_vs_dbscan.to_string())
print(f"Agreement on the residues that are not outliers (ARI): {ari_db:.3f}")

print("\n[3c  OUTLIERS]")
print(f"Outliers: {is_outlier.sum():,} of {len(df):,} ({100 * is_outlier.mean():.1f}%)")
print(pd.DataFrame({"outliers": outlier_count,
                    "%_of_type": outlier_share.round(1)}).sort_values(
                        "outliers", ascending=False).to_string())

print(f"\n[4  PRO ONLY: {is_pro.sum():,} residues]")
print(f"phi of PRO, 5% / 50% / 95% of residues: "
      f"{np.percentile(phi[is_pro], [5, 50, 95]).round().tolist()} | "
      f"PRO residues with phi > 0: {np.sum(phi[is_pro] > 0)}")
print(f"With the parameters of part 3 (min_samples = {MIN_SAMPLES}): "
      f"{labels_pro_q3.max() + 1} clusters, {np.sum(labels_pro_q3 == -1)} outliers "
      f"({100 * np.mean(labels_pro_q3[is_pro] == -1):.1f}%)")
print(f"With min_samples = {PRO_MIN_SAMPLES}: {labels_pro.max() + 1} clusters, "
      f"{np.sum(labels_pro == -1)} outliers "
      f"({100 * np.mean(labels_pro[is_pro] == -1):.1f}%)")
for c, name in enumerate(names_pro):
    print(f"   {name}: {np.sum(labels_pro == c):,} residues, "
          f"centre ({centres_pro[c, 0]:.0f}, {centres_pro[c, 1]:.0f})")
print("Other parameter values (PRO only):")
print(sweep_pro.to_string(index=False))
print("\nWhere the PRO residues are in the general clusters (rows) and in their own (columns):")
print(pro_general_vs_own.to_string())

print("\nFigures saved in", os.path.join(HERE, "figures"))
for f in ["figure8_dbscan_parameters.png", "figure9_dbscan_clusters.png",
          "figure10_outliers_by_residue.png", "figure11_dbscan_pro.png"]:
    print("  ", f)
print(line)
