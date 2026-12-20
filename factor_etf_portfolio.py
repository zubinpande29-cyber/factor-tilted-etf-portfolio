"""Factor-tilted ETF portfolios vs SPY. Run: python3 factor_etf_portfolio.py
Downloads ETF prices (yfinance, cached to etf_prices_daily.csv) and reads Ken French
FF5 + Momentum CSVs (ff5.zip / mom.zip already unzipped in this folder)."""
import os, json, numpy as np, pandas as pd, yfinance as yf, statsmodels.api as sm
from scipy.optimize import minimize
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
TICK = ["SPY","VLUE","QUAL","MTUM","USMV","IJR"]; FAC = ["VLUE","QUAL","MTUM","USMV"]
COST = 0.0002; rng = np.random.default_rng(42)

if not os.path.exists("etf_prices_daily.csv"):
    yf.download(TICK, start="2010-01-01", auto_adjust=True, progress=False)["Close"].to_csv("etf_prices_daily.csv")
px = pd.read_csv("etf_prices_daily.csv", index_col=0, parse_dates=True)
incep = {t: str(px[t].first_valid_index().date()) for t in TICK}
m = px.resample("ME").last(); m.index = m.index.to_period("M")
# drop current incomplete month
last_full = (pd.Timestamp(px.index[-1]) + pd.offsets.MonthEnd(0)).to_period("M")
if px.index[-1] < px.index[-1] + pd.offsets.MonthEnd(0): m = m[m.index < last_full]
R = m.pct_change()

def ff(fn, cols):
    rows = []
    for l in open(fn):
        p = [x.strip() for x in l.split(",")]
        if len(p) == len(cols)+1 and p[0].isdigit() and len(p[0]) == 6: rows.append(p)
    d = pd.DataFrame(rows).set_index(0).astype(float)/100; d.columns = cols
    d.index = pd.PeriodIndex(d.index, freq="M"); return d
F = ff("F-F_Research_Data_5_Factors_2x3.csv", ["Mkt-RF","SMB","HML","RMW","CMA","RF"]).join(
    ff("F-F_Momentum_Factor.csv", ["MOM"]), how="inner")
R = R.loc[R[FAC+["SPY"]].dropna().index[0]:].dropna(subset=FAC+["SPY"])
R = R[R.index.isin(F.index)]
rf = F["RF"].reindex(R.index)

def erc(cov):
    n = len(cov); f = lambda w: np.sum((w*(cov@w)/ (w@cov@w) - 1/n)**2)
    r = minimize(f, np.ones(n)/n, bounds=[(0,1)]*n, constraints={"type":"eq","fun":lambda w: w.sum()-1})
    return r.x
def weights(t_idx, kind):
    hist = R[FAC].iloc[max(0,t_idx-36):t_idx]      # data strictly before month t
    if kind=="EW": return np.ones(4)/4
    if kind=="InvVol": v = 1/hist.iloc[-12:].std(); return (v/v.sum()).values
    if kind=="ERC": return erc(hist.cov().values)
    if kind=="Timed":
        ex = (1+R[FAC].iloc[t_idx-12:t_idx]).prod()-(1+R["SPY"].iloc[t_idx-12:t_idx]).prod()
        w = pd.Series(0.0, index=FAC); w[ex.nlargest(2).index] = .5; return w.values
START = 12  # first backtest month needs 12 prior months
def run(kind):
    ret, to, w_prev = [], [], None
    for i in range(START, len(R)):
        w = weights(i, kind); r = R[FAC].iloc[i].values
        turn = np.abs(w - w_prev).sum() if w_prev is not None else 1.0  # w_prev = drifted weights
        ret.append(w@r - COST*turn); to.append(turn)
        w_prev = w*(1+r)/(1+w@r)
    return pd.Series(ret, R.index[START:]), np.mean(to[1:])*12
S, TO = {}, {}
S["SPY"] = R["SPY"].iloc[START:]; TO["SPY"] = 0.0
for k in ["EW","InvVol","ERC","Timed"]: S[k], TO[k] = run(k)
S = pd.DataFrame(S); rf = rf.loc[S.index]; bench = S["SPY"]
NAMES = {"SPY":"SPY","EW":"Equal-wt blend","InvVol":"Inv-vol blend","ERC":"ERC blend","Timed":"Factor-timed top2"}

def stats(r, b, rfx):
    n = len(r); ann = (1+r).prod()**(12/n)-1; vol = r.std()*np.sqrt(12)
    sh = (r-rfx).mean()/r.std()*np.sqrt(12); cum = (1+r).cumprod(); mdd = (cum/cum.cummax()-1).min()
    a = r-b; te = a.std()*np.sqrt(12); ir = a.mean()*12/te if te>0 else np.nan
    return dict(AnnRet=ann,Vol=vol,Sharpe=sh,MaxDD=mdd,TE=te,IR=ir)
tab = pd.DataFrame({NAMES[k]: stats(S[k], bench, rf) for k in S}).T
tab["Turnover/yr"] = [TO[k] for k in S]
cal = (1+S).groupby(S.index.year).prod()-1
print("Sample:", S.index[0], "to", S.index[-1], len(S), "months"); print("Inception:", incep)
print(tab.round(3)); print("\nCalendar-year returns:\n", cal.round(3))
for k in S: print(NAMES[k], "best", cal[k].idxmax(), round(cal[k].max(),3), "worst", cal[k].idxmin(), round(cal[k].min(),3))

# Attribution: FF5+MOM, Newey-West(6)
X = sm.add_constant(F.loc[S.index, ["Mkt-RF","SMB","HML","RMW","CMA","MOM"]]); att = {}
for k in list(S)+FAC:
    y = (S[k] if k in S else R[k].loc[S.index]) - rf
    f = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags":6})
    att[k] = {"alpha_ann": f.params["const"]*12, "alpha_t": f.tvalues["const"], "R2": f.rsquared,
              **{c: f.params[c] for c in X.columns[1:]}, **{"t_"+c: f.tvalues[c] for c in X.columns[1:]}}
att = pd.DataFrame(att).T; print("\nFF5+MOM attribution (HAC):\n", att.round(3).to_string())

# Sub-periods
subs = {"2015-2019":("2015-01","2019-12"),"2020":("2020-01","2020-12"),"2022":("2022-01","2022-12")}
sub = {}
for nm,(a,b) in subs.items():
    s = S.loc[a:b]; sub[nm] = {NAMES[k]: (1+s[k]).prod()**(12/len(s))-1 for k in S}
    sub[nm] = pd.Series(sub[nm])
sub = pd.DataFrame(sub); print("\nSub-period annualized returns:\n", sub.round(3))
subS = pd.DataFrame({nm: {NAMES[k]: (S.loc[a:b][k]-rf.loc[a:b]).mean()/S.loc[a:b][k].std()*np.sqrt(12) for k in S} for nm,(a,b) in subs.items()})
print("Sub-period Sharpe:\n", subS.round(2))

# Stationary-ish block bootstrap (circular blocks of 6) on Sharpe diff vs SPY
def boot(k, B=5000, L=6):
    x = (S[[k,"SPY"]].sub(rf, axis=0)).values; n = len(x); nb = int(np.ceil(n/L)); d = []
    for _ in range(B):
        st = rng.integers(0,n,nb); idx = ((st[:,None]+np.arange(L))%n).ravel()[:n]; z = x[idx]
        d.append(z[:,0].mean()/z[:,0].std()*np.sqrt(12) - z[:,1].mean()/z[:,1].std()*np.sqrt(12))
    d = np.array(d); return np.percentile(d,[2.5,97.5]), (d<=0).mean()
bt = {}
for k in ["EW","InvVol","ERC","Timed"]:
    ci,p = boot(k); pt = tab.loc[NAMES[k],"Sharpe"]-tab.loc["SPY","Sharpe"]; bt[NAMES[k]] = dict(diff=pt, lo=ci[0], hi=ci[1], p_le0=p)
bt = pd.DataFrame(bt).T; print("\nBootstrap Sharpe diff vs SPY:\n", bt.round(3))

# Fee note & holdings correlation
print("\nCorr of monthly returns:\n", R[FAC+["SPY"]].loc[S.index].corr().round(2))
tab.to_csv("results_summary.csv"); cal.to_csv("results_calendar_years.csv"); att.to_csv("results_ff_attribution.csv")
sub.to_csv("results_subperiods_ret.csv"); subS.to_csv("results_subperiods_sharpe.csv"); bt.to_csv("results_bootstrap.csv")
S.to_csv("results_monthly_returns.csv")

# Charts
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
col = {"SPY":"#222222","EW":"#1f77b4","InvVol":"#2ca02c","ERC":"#9467bd","Timed":"#d62728"}
fig,ax = plt.subplots(1,2,figsize=(12,4.5))
for k in S:
    c = (1+S[k]).cumprod(); ax[0].plot(c.index.to_timestamp(), c, label=NAMES[k], color=col[k], lw=2 if k=="SPY" else 1.4)
    ax[1].plot(c.index.to_timestamp(), c/c.cummax()-1, color=col[k], lw=1.2)
ax[0].set_title("Growth of $1 (net of 2 bps costs)"); ax[0].legend(frameon=False); ax[1].set_title("Drawdown")
plt.tight_layout(); plt.savefig("chart_growth_drawdown.png", dpi=140); plt.close()
fig,ax = plt.subplots(figsize=(8,4.5)); cols = ["Mkt-RF","SMB","HML","RMW","CMA","MOM"]
w = 0.13
for i,k in enumerate(["VLUE","QUAL","MTUM","USMV","EW","Timed"]):
    ax.bar(np.arange(6)+i*w, att.loc[k, cols].astype(float), w, label=NAMES.get(k,k))
ax.set_xticks(np.arange(6)+2.5*w); ax.set_xticklabels(cols); ax.axhline(0,color="k",lw=.6)
ax.set_title("FF5+MOM betas of factor ETFs and blends"); ax.legend(frameon=False,fontsize=8,ncol=3)
plt.tight_layout(); plt.savefig("chart_factor_loadings.png", dpi=140)
