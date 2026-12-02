# Fig. S2: observed and imputed AB anomalies
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import os; os.environ.setdefault('SITES', '4')
import numpy as np, pandas as pd
from wp8_common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

# --- Load data and imputation results
d=load_full(); w=d[window(d).values].reset_index(drop=True)
miss=w.AB_anom.isna().values; labs=w.lab[miss].tolist(); y=w.AB_anom.values.astype(float)
iv=pd.read_csv(RES / 'wp8_imputed_values.csv').set_index('season').loc[labs]
dr=pd.read_csv(RES / 'wp8_mi_draws.csv'); dB=dr[dr.scheme=='MI-B'][labs].values
yrs=(w.year+(w.sidx-1)/4).values

# --- Figure
fig,ax=plt.subplots(figsize=(9,3.6))
for row in dB: ax.plot(yrs[miss],row,'o',ms=2.2,color='#9aa7c7',alpha=.35,zorder=1)
ax.plot(yrs,y,'-o',ms=2.5,lw=1,color='#3b3b3b',label='Observed AB anomaly (n = 75)',zorder=3)
k=iv.kalman_point_this_fit.values; s=iv.pred_sd_incl_noise.values
ax.fill_between(yrs[miss],k-1.96*s,k+1.96*s,color='#5470c6',alpha=.15,label='95% predictive band (LLT model)')
ax.plot(yrs[miss],k,'s',ms=4,color='#5470c6',label='Kalman-smoothed imputation (values used in the analyses)',zorder=4)
ax.plot([],[],'o',ms=3,color='#9aa7c7',label='Multiple-imputation draws (MI-B, M = 50)')
ax.axhline(0,color='grey',lw=.5); ax.set_xlim(2001,2010.5); ax.set_ylabel('AB anomaly (g DW 100 cm$^{-2}$)')
ax.legend(fontsize=7,loc='upper left',frameon=False)
fig.tight_layout(); fig.savefig(RP.FIGURES / 'FigS2_imputation.png',dpi=200)
print(dict(zip(labs,np.round(k,3))))
