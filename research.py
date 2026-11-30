import numpy as np
import pandas as pd
from engine import evaluate, indicators

def backtest(raw, benchmark, qqq, spy, params, days=120, hold=20, target_r=3., cost_bps=10):
    """Single-symbol, sequential daily trades; next open execution, stop first on ambiguous bars."""
    d=raw.sort_index(); b=benchmark.sort_index(); m=[]
    for frame in (qqq,spy):
        z=indicators(frame); m.append(z.Close>z.SMA50)
    rows=[]; i=max(252,len(d)-days); fee=cost_bps/10000
    while i<len(d)-1:
        date=d.index[i]; market=all(bool(s.get(date,False)) for s in m)
        try: r=evaluate(d.iloc[:i+1],b.loc[:date],market_ok=market,**params)
        except ValueError: i+=1; continue
        if r['status']!='突破确认': i+=1; continue
        j=i+1; entry=float(d.Open.iloc[j])*(1+fee); stop=r['stop']; risk=entry-stop
        if not (stop>0 and risk>0 and 100*risk/entry<=params['max_stop'] and 0<=100*(entry/r['pivot']-1)<=params['max_extension']): i+=1; continue
        target=entry+target_r*risk; end=min(j+hold-1,len(d)-1); exit_price=None; why='到期'; false_break=False
        for k in range(j,end+1):
            bar=d.iloc[k]; false_break |= bool(bar.Close<r['pivot'])
            if bar.Open<=stop: exit_price=float(bar.Open); why='跳空止损'
            elif bar.Low<=stop: exit_price=stop; why='止损'
            elif bar.Open>=target: exit_price=float(bar.Open); why='目标'
            elif bar.High>=target: exit_price=target; why='目标'
            if exit_price is not None: break
        if exit_price is None:
            k=end
            if end<j+hold-1: break # exclude still-open trade
            exit_price=float(d.Close.iloc[k])
        exit_price*=1-fee
        rows.append({'信号日':date,'入场日':d.index[j],'出场日':d.index[k],'入场':entry,'止损':stop,'出场':exit_price,'R':(exit_price-entry)/risk,'收益%':100*(exit_price/entry-1),'原因':why,'收盘跌回Pivot':false_break})
        i=k+1
    return pd.DataFrame(rows)

def stats(trades):
    if trades.empty: return {}
    r=trades.R; eq=np.r_[0.,r.cumsum().to_numpy()]; losses=-r[r<0].sum()
    return {'交易数':len(r),'胜率%':100*(r>0).mean(),'平均R':r.mean(),'盈利因子':r[r>0].sum()/losses if losses>0 else np.nan,'累计R':r.sum(),'已平仓R最大回撤':float((np.maximum.accumulate(eq)-eq).max()),'跌回Pivot%':100*trades['收盘跌回Pivot'].mean()}
