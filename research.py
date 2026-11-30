import numpy as np
import pandas as pd
from engine import evaluate, indicators, SetupTracker

def backtest(raw, benchmark, qqq, spy, params, days=120, hold=20, target_r=3., cost_bps=10, diagnostics=False, wait=10):
    """Single-symbol, sequential daily trades; next open execution, stop first on ambiguous bars."""
    d=raw.sort_index(); b=benchmark.sort_index(); m=[]
    for frame in (qqq,spy):
        z=indicators(frame); m.append(z.Close>z.SMA50)
    market_frame=indicators(spy)
    regime=pd.Series(np.select([(market_frame.Close>market_frame.SMA200)&(market_frame.SMA50>market_frame.SMA200)&(market_frame.SMA200>market_frame.SMA200.shift(20)),(market_frame.Close<market_frame.SMA200)&(market_frame.SMA50<market_frame.SMA200)&(market_frame.SMA200<market_frame.SMA200.shift(20))],['牛市','熊市'],default='震荡/过渡'),index=market_frame.index)
    regime=regime.where(market_frame.SMA200.shift(20).notna(),'历史不足')
    rows=[]; i=max(251,len(d)-days); tracker=SetupTracker(wait); fee=cost_bps/10000
    prepared=indicators(d); diag={'可评估日':0,'趋势模板':0,'相对强度':0,'有效收缩及支撑':0,'缩量':0,'ATR/布林带收缩':0,'形态分':0,'收盘突破':0,'突破放量':0,'风险及追高限制':0,'大盘过滤':0,'次日入场':0,'未平仓':0,'数据不足':0,'形态锁定':0,'等待突破':0,'形态失效/到期':0,'独立突破事件':0}; reasons={}
    def reject(k): reasons[k]=reasons.get(k,0)+1
    while i<len(d)-1:
        date=d.index[i]; market=all(bool(s.get(date,False)) for s in m)
        try: r=evaluate(prepared.iloc[max(0,i-320):i+1],b.loc[:date],market_ok=market,prepared=True,**params)
        except ValueError: diag['数据不足']+=1; i+=1; continue
        diag['可评估日']+=1
        gates={**r['setup_checks'],**{k:r['entry_checks'][k] for k in ['收盘突破','突破放量','风险及追高限制','大盘过滤']}}
        for k,v in gates.items():
            if not v: reject(k); break
            diag[k]+=1
        r,event=tracker.step(r,prepared.iloc[i],prepared.Close.iloc[i-1],params)
        state=r['tracker_state']
        if state in ('形态锁定','等待突破','形态失效/到期'): diag[state]+=1
        if event is not None: diag['独立突破事件']+=1
        if r['status']!='突破确认':
            if event is not None:
                reject('锁定后突破：'+next((k for k,v in r['entry_checks'].items() if not v),'未知'))
            i+=1; continue
        j=i+1; entry=float(d.Open.iloc[j])*(1+fee); stop=r['stop']; risk=entry-stop
        if not (stop>0 and risk>0 and 100*risk/entry<=params['max_stop'] and 0<=100*(entry/r['pivot']-1)<=params['max_extension']): reject('次日跳空/风险限制'); i+=1; continue
        diag['次日入场']+=1
        target=entry+target_r*risk; end=min(j+hold-1,len(d)-1); exit_price=None; why='到期'; false_break=False
        for k in range(j,end+1):
            bar=d.iloc[k]
            if bar.Open<=stop: exit_price=float(bar.Open); why='跳空止损'
            elif bar.Low<=stop: exit_price=stop; why='止损'
            elif bar.Open>=target: exit_price=float(bar.Open); why='目标'
            elif bar.High>=target: exit_price=target; why='目标'
            if exit_price is not None: break
            false_break |= bool(bar.Close<r['pivot'])
        if exit_price is None:
            k=end
            if end<j+hold-1: diag['未平仓']+=1; break # exclude still-open trade
            exit_price=float(d.Close.iloc[k])
        exit_price*=1-fee
        rows.append({'信号日':date,'市场环境':regime.get(date,'历史不足'),'入场日':d.index[j],'出场日':d.index[k],'入场':entry,'止损':stop,'出场':exit_price,'R':(exit_price-entry)/risk,'收益%':100*(exit_price/entry-1),'原因':why,'收盘跌回Pivot':false_break})
        tracker.active=None; i=k+1
    return (pd.DataFrame(rows),diag,reasons) if diagnostics else pd.DataFrame(rows)

def stats(trades):
    if trades.empty: return {}
    r=trades.R; eq=np.r_[0.,r.cumsum().to_numpy()]; losses=-r[r<0].sum()
    return {'交易数':len(r),'胜率%':100*(r>0).mean(),'平均R':r.mean(),'盈利因子':r[r>0].sum()/losses if losses>0 else np.nan,'累计R':r.sum(),'已平仓R最大回撤':float((np.maximum.accumulate(eq)-eq).max()),'跌回Pivot%':100*trades['收盘跌回Pivot'].mean()}
