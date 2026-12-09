"""
Makes the three charts for our STAT 486 slides:
  1. genre_counts.png  - how many shows have each genre (slide: "The Need For Oversampling")
  2. macro_vs_micro.png - how much each genre counts in micro-F1 vs macro-F1 (slide: "Metrics")
  3. results.png        - final results from experiment.ipynb (slide: "Results")

Run from the repo folder (where cleaned_animes.csv is):
    uv run python make_slide_figures.py
"""

import ast
import pandas as pd
import matplotlib.pyplot as plt

# ---------- shared settings ----------
GRAY = "#8A94A6"        # common genres
LIGHT_GRAY = "#B4BCC9"
ORANGE = "#D0842D"      # rare genres / SMOTE
BLUE = "#4F7CC4"        # weighted logistic regression
TEAL = "#00897B"        # GGOS (ours)
BASE_GRAY = "#A9B0BA"   # plain logistic regression

plt.rcParams["font.size"] = 14
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


# ---------- load the data and count genres ----------
df = pd.read_csv("cleaned_animes.csv")
# genre_list is saved as text like "['Action', 'Sci-Fi']", so turn it back into a list
df["genre_list"] = df["genre_list"].apply(ast.literal_eval)

genre_counts = df["genre_list"].explode().value_counts()   # most common first
rare_genres = genre_counts.tail(4).index                     # the 4 rarest
print(genre_counts)


# ---------- 1. genre counts bar chart ----------
counts = genre_counts.sort_values()                          # smallest at the bottom
colors = [ORANGE if genre in rare_genres else GRAY for genre in counts.index]

fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(counts.index, counts.values, color=colors)

# write the number next to the 3 biggest and the 4 smallest bars
label_these = list(counts.index[:4]) + list(counts.index[-3:])
for genre, value in counts.items():
    if genre in label_these:
        ax.text(value + 30, genre, f"{value:,}", va="center")

ax.set_xlabel("Shows with this genre")
ax.xaxis.grid(True, color="#E5E7EB")
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("genre_counts.png", dpi=200)
plt.close()


# ---------- 2. macro vs micro "share of the score" chart ----------
# micro-F1: each genre counts by how many labels it has
# macro-F1: every genre counts equally (1 / number of genres)
share_micro = genre_counts / genre_counts.sum()
n_genres = len(genre_counts)

fig, ax = plt.subplots(figsize=(11.5, 3))
left_micro = 0
for i, genre in enumerate(genre_counts.index):           # biggest genre first
    if genre in rare_genres:
        color = ORANGE
    else:
        color = GRAY if i % 2 == 0 else LIGHT_GRAY
    # top bar: micro-F1
    ax.barh(1, share_micro[genre], left=left_micro, color=color, edgecolor="white", height=0.6)
    left_micro += share_micro[genre]
    # bottom bar: macro-F1
    ax.barh(0, 1 / n_genres, left=i / n_genres, color=color, edgecolor="white", height=0.6)

ax.set_yticks([0, 1])
ax.set_yticklabels(["Macro-F1\n(each genre equal)", "Micro-F1\n(pooled decisions)"])
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
ax.set_xlabel("Share of the score")

rare_micro = share_micro[rare_genres].sum()
rare_macro = len(rare_genres) / n_genres
ax.set_title(f"4 rarest genres: {rare_micro:.1%} of micro-F1 vs {rare_macro:.0%} of macro-F1",
             fontsize=14)
plt.tight_layout()
plt.savefig("macro_vs_micro.png", dpi=200)
plt.close()


# ---------- 3. final results bar chart ----------
# These numbers are the output of experiment.ipynb, cell 10:
#   results.groupby('method')[['macro_f1','micro_f1']].agg(['mean','std'])
# If you run this inside experiment.ipynb instead, you can build this table
# from the `results` DataFrame directly.
summary = pd.DataFrame({
    "method":     ["Logistic regression", "Weighted LR", "SMOTE",  "GGOS (ours)"],
    "macro_mean": [0.300152,              0.370687,      0.392557, 0.385380],
    "macro_sd":   [0.001238,              0.003820,      0.007033, 0.010357],
    "micro_mean": [0.430963,              0.465533,      0.525868, 0.520307],
    "micro_sd":   [0.001155,              0.003348,      0.004051, 0.018157],
})
method_colors = [BASE_GRAY, BLUE, ORANGE, TEAL]

fig, ax = plt.subplots(figsize=(9, 5.5))
bar_width = 0.2
for i, row in summary.iterrows():
    # x positions: macro group at 0, micro group at 1, bars side by side
    x_macro = 0 + (i - 1.5) * bar_width
    x_micro = 1 + (i - 1.5) * bar_width
    ax.bar([x_macro, x_micro], [row["macro_mean"], row["micro_mean"]],
           width=bar_width * 0.95, color=method_colors[i], label=row["method"])
    ax.errorbar([x_macro, x_micro], [row["macro_mean"], row["micro_mean"]],
                yerr=[row["macro_sd"], row["micro_sd"]],
                fmt="none", ecolor="black", capsize=5)
    # number on top of each bar
    ax.text(x_macro, row["macro_mean"] + row["macro_sd"] + 0.01, f"{row['macro_mean']:.3f}", ha="center")
    ax.text(x_micro, row["micro_mean"] + row["micro_sd"] + 0.01, f"{row['micro_mean']:.3f}", ha="center")

ax.set_xticks([0, 1])
ax.set_xticklabels(["Macro-F1\n(rare genres count equally)", "Micro-F1\n(pooled over all labels)"])
ax.set_ylabel("Test F1 (mean ± SD, 3 seeds)")
ax.set_ylim(0, 0.62)
ax.yaxis.grid(True, color="#E5E7EB")
ax.set_axisbelow(True)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False, fontsize=12)
plt.tight_layout()
plt.savefig("results.png", dpi=200)
plt.close()

print("Saved genre_counts.png, macro_vs_micro.png, results.png")
