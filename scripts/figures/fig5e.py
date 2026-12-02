# Fig. 5e and Fig. S5: annual PMM and AB time series
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

# --- Plot style
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})

# --- Panel
def panel(csv,out,title,label,size):
    d=pd.read_csv(csv)
    fig,ax=plt.subplots(figsize=size)
    ax.set_facecolor('#ebebeb'); ax.grid(color='white',lw=1); ax.set_axisbelow(True)
    ax.bar(d.year,d.PMMANN0,width=0.5,color='#0000ff',label='PMM (annual mean)',zorder=2)
    ax.set_ylim(-5.3,6.6); ax.set_ylabel('PMM'); ax.set_xlabel('Year'); ax.set_xlim(2000,2022); ax.set_xticks([2000,2005,2010,2015,2020])
    ax2=ax.twinx(); ax2.set_ylim(-2.65,3.3)
    ax2.plot(d.year,d.AB_annual_z,color='#f8766d',lw=2.4,zorder=3,label='AB anomaly (standardized)')
    ax2.set_ylabel('AB anomaly (standardized)',color='#d9534f')
    for s in ['top']: ax.spines[s].set_visible(False); ax2.spines[s].set_visible(False)
    ax.text(0.985,0.96,label,transform=ax.transAxes,ha='right',va='top',color='#c9302c',fontsize=9.5,bbox=dict(facecolor='white',edgecolor='none',alpha=0.85,pad=2),zorder=5)
    h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
    ax.legend(h1+h2,l1+l2,loc='upper left',fontsize=8.5,frameon=False,ncol=2)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=12)
    fig.tight_layout(); fig.savefig(out,dpi=300); plt.close(fig)

# --- Figures
R = RP.RESULTS / 'composites'
panel(R / 'Fig5e_data_4site.csv', RP.FIGURES / 'Fig5e_panel_4site.png', '(e) PMM and seagrass index',
      'r = −0.59 (n = 19 years); autocorrelation-adjusted p = 0.13', (10.4, 2.75))
panel(R / 'Fig5e_data_5site.csv', RP.FIGURES / 'FigS5_5site.png', 'PMM and seagrass AB, five-meadow composite',
      'r = −0.58 (n = 19 years); autocorrelation-adjusted p = 0.14', (10.6, 3.75))
