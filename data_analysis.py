"""Exploratory data analysis of the dataset used in the ML and ANN models (Figures 7-9) and experimental uncertainty.

Runs 1-8 and the mean of the central-point replicates: 153 observations. Writes to the folder data_analysis:
fig7_histograms.png, fig8_boxplots.png, fig9_heatmap.png, pearson_correlation.csv, descriptive_statistics.csv and
replicate_sd.csv (standard deviations of the three central-point replicates, in percentage points).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kinetic_model as km

OUT = 'data_analysis'
RESP = {'X': 'Glycerol conversion (%)', 'S_TAG': 'TAG selectivity (%)', 'S_DAG': 'DAG selectivity (%)',
        'S_MAG': 'MAG selectivity (%)'}


def main():
    os.makedirs(OUT, exist_ok=True)
    D = km.load_data(km.DATA)
    df = pd.DataFrame({'run': np.array(D['runs'])[D['idx']], 'kind': D['kind'][D['idx']], 'Time (min)': D['t'],
                       'Temperature (°C)': D['T'], 'Catalyst mass (g)': D['m'], 'Molar ratio (AA:G)': D['MR'],
                       **{name: D[v] for v, name in RESP.items()}})
    ml = df[df.kind == 'design'].drop(columns=['run', 'kind'])
    print(len(ml), 'observations')
    ml.describe().T.round(3).to_csv(f'{OUT}/descriptive_statistics.csv')

    # Histograms (Figure 7) and boxplots (Figure 8)
    fig, axs = plt.subplots(2, 4, figsize=(10, 5))
    for ax, c in zip(axs.flat, ml.columns):
        ax.hist(ml[c], bins=10, color='#2a78d6', edgecolor='white')
        ax.set_xlabel(c); ax.set_ylabel('Count')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig7_histograms.png', dpi=300); plt.close(fig)

    fig, axs = plt.subplots(2, 4, figsize=(10, 6))
    line = dict(color='#1b3a5c', linewidth=1.2)
    for ax, c in zip(axs.flat, ml.columns):
        ax.boxplot(ml[c], widths=0.45, patch_artist=True, boxprops=dict(facecolor='#a9c9ef', edgecolor='#1b3a5c', linewidth=1.2),
                   whiskerprops=line, capprops=line, medianprops=dict(color='#c0392b', linewidth=2.2),
                   flierprops=dict(marker='o', markersize=4, markerfacecolor='#1b3a5c', markeredgecolor='white', markeredgewidth=0.4))
        ax.set_title(c, fontsize=10); ax.set_xticks([]); ax.set_xlim(0.5, 1.5); ax.margins(y=0.08)
        levels = np.unique(ml[c])
        ax.yaxis.set_major_locator(plt.FixedLocator(levels) if len(levels) == 3 else plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.grid(True, color='#e3e3e3', linewidth=0.7); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(h_pad=2.5, w_pad=2.5); fig.savefig(f'{OUT}/fig8_boxplots.png', dpi=300); plt.close(fig)

    # Pearson correlation (Figure 9)
    R = ml.corr()
    R.round(3).to_csv(f'{OUT}/pearson_correlation.csv')
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(8), R.columns, rotation=45, ha='right'); ax.set_yticks(range(8), R.columns)
    for i in range(8):
        for j in range(8):
            r = R.iat[i, j]
            ax.text(j, i, f'{r:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(r) > 0.6 else 'black')
    fig.colorbar(im, label='Pearson correlation coefficient', shrink=0.8)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig9_heatmap.png', dpi=300); plt.close(fig)
    print(R.round(2).to_string())

    # Standard deviation of the three central-point replicates at each sampling time (t > 0)
    sd = df[(df.kind == 'cp_replicate') & (df['Time (min)'] > 0)].groupby('Time (min)')[list(RESP.values())].std(ddof=1)
    sd.loc['pooled (root mean square)'] = np.sqrt((sd ** 2).mean())
    sd.round(2).to_csv(f'{OUT}/replicate_sd.csv')
    print(sd.round(1).to_string())


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # read and write in the folder of this file
    main()
