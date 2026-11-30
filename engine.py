"""Daily-bar VCP heuristic. All signals use only the supplied completed bars."""
import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = {'趋势':25,'相对强度':20,'波动收缩':25,'成交量':20,'价格结构':10}

def clip(x): return float(np.clip(x,0,100))
def indicators(raw):
    d=raw.copy().sort_index(); d=d[~d.index.duplicated(keep='last')].dropna(subset=['Open','High','Low','Close','Volume'])
    c=d.Close; v=d.Volume
    for n in (20,50,150,200): d[f'SMA{n}']=c.rolling(n).mean()
    for n in (20,50,200): d[f'EMA{n}']=c.ewm(span=n,adjust=False).mean()
    tr=pd.concat([d.High-d.Low,(d.High-c.shift()).abs(),(d.Low-c.shift()).abs()],axis=1).max(axis=1)
    d['ATR']=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean(); d['ATR%']=100*d.ATR/c
    sd=c.rolling(20).std(ddof=0); d['BBmid']=d.SMA20; d['BBupper']=d.SMA20+2*sd; d['BBlower']=d.SMA20-2*sd; d['BBW']=100*(d.BBupper-d.BBlower)/d.BBmid
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); d['RSI']=100-100/(1+gain/loss.replace(0,np.nan)); d.loc[(loss==0)&(gain>0),'RSI']=100; d.loc[(loss==0)&(gain==0),'RSI']=50
    d['MACD']=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); d['MACDsignal']=d.MACD.ewm(span=9,adjust=False).mean(); d['MACDhist']=d.MACD-d.MACDsignal
    d['VMA50']=v.shift(1).rolling(50).mean(); d['RVOL']=v/d.VMA50.replace(0,np.nan)
    up=d.High.diff(); down=-d.Low.diff(); tr=d.ATR.replace(0,np.nan)
    d["VCP_DIplus"]=100*up.where((up>down)&(up>0),0).ewm(alpha=1/14,adjust=False).mean()/tr
    d["VCP_DIminus"]=100*down.where((down>up)&(down>0),0).ewm(alpha=1/14,adjust=False).mean()/tr
    dx=100*(d.VCP_DIplus-d.VCP_DIminus).abs()/(d.VCP_DIplus+d.VCP_DIminus).replace(0,np.nan)
    d["VCP_ADX"]=dx.ewm(alpha=1/14,adjust=False).mean()
    return d

def swings(d, window=3, lookback=100):
    """Confirmed local extrema only; last window bars cannot confirm a swing."""
    s=d.tail(lookback); h=s.High.to_numpy(); l=s.Low.to_numpy(); piv=[]
    for i in range(window,len(s)-window):
        hi=h[i]>max(h[i-window:i]) and h[i]>=max(h[i+1:i+window+1]); lo=l[i]<min(l[i-window:i]) and l[i]<=min(l[i+1:i+window+1])
        if hi==lo: continue
        kind,val=('H',h[i]) if hi else ('L',l[i]); p=(kind,float(val),s.index[i])
        if piv and piv[-1][0]==kind:
            if (kind=='H' and val>piv[-1][1]) or (kind=='L' and val<piv[-1][1]): piv[-1]=p
        else: piv.append(p)
    pairs=[]
    for a,b in zip(piv,piv[1:]):
        if a[0]=='H' and b[0]=='L' and a[1]>b[1]>0: pairs.append({'high':a[1],'low':b[1],'high_date':a[2],'low_date':b[2],'depth':100*(a[1]-b[1])/a[1]})
    return pairs

def evaluate(raw, benchmark, weights=None, min_rvol=1.5, max_depth=8., max_stop=8., max_extension=3., atr_buffer=.25, market_ok=True, require_market=True, min_shape=65., min_pairs=2, min_checks=7, max_dry=.85, max_vol_ratio=1., min_rs=0., prepared=False):
    d=raw if prepared else indicators(raw); b=benchmark.Close.sort_index(); weights=weights or DEFAULT_WEIGHTS
    if len(d)<252: raise ValueError('至少需要252根完整日线')
    if not np.isfinite(d.iloc[-1][['SMA200','ATR','BBW','RVOL']].astype(float)).all(): raise ValueError('指标数据不完整或成交量无效')
    x=d.iloc[-1]; p=d.iloc[-2]; c=float(x.Close); base=d.iloc[:-1]; z=base.iloc[-1]; bc=float(z.Close); hi=float(base.High.tail(252).max()); lo=float(base.Low.tail(252).min())
    checks=[bc>z.SMA150 and bc>z.SMA200,z.SMA150>z.SMA200,z.SMA200>base.SMA200.iloc[-22],z.SMA50>z.SMA150 and z.SMA50>z.SMA200,bc>z.SMA50,bc>=1.3*lo,bc>=.75*hi]
    aligned=pd.concat([d.Close.rename('stock'),b.rename('bench')],axis=1,join='inner').dropna()
    if len(aligned)<121 or aligned.index[-1]!=d.index[-1]: raise ValueError('基准行情不足或日期不一致')
    rel={n:100*((aligned.stock.iloc[-1]/aligned.stock.iloc[-n-1])/(aligned.bench.iloc[-1]/aligned.bench.iloc[-n-1])-1) for n in (20,60,120)}
    rs=clip(50+2*sum(rel.values())/3)
    allpairs=swings(base); pairs=[]
    # Find most recent suffix of successively contracting pullbacks, ignoring tiny noise.
    usable=[q for q in allpairs if q['depth']>=1.0]
    for q in usable[-5:]:
        if pairs and (q['depth']>=pairs[-1]['depth'] or q['low']<pairs[-1]['low']): pairs=[]
        pairs.append(q)
    depths=[q['depth'] for q in pairs]; last=pairs[-1] if pairs else None
    pivot=float(last['high']) if last else np.nan; support=float(last['low']) if last else np.nan
    # Require a recent last swing, and invalidate if its support was breached before signal day.
    fresh=bool(last and len(base.loc[last['low_date']:])<=25 and base.loc[last['low_date']:,'Low'].min()>=support-1e-8)
    atr_ratio=float(z['ATR%']/base['ATR%'].tail(60).median()); bbw_ratio=float(z.BBW/base.BBW.tail(60).median())
    dry=float(base.Volume.tail(5).mean()/base.Volume.tail(50).mean())
    # Shape component scores use a more interpretable 100-point scale.
    contraction=clip(35*min(len(pairs)/3,1)+25*clip((1.25-atr_ratio)*100)/100+25*clip((1.25-bbw_ratio)*100)/100+15*bool(last and last['depth']<=max_depth))
    volume=clip(100*(1.4-dry)); structure=clip(40*bool(fresh)+30*bool(len(pairs)>=2)+30*bool(last and 0<=100*(pivot-bc)/pivot<=10))
    # Continuous strength is separate from binary eligibility. All inputs known on signal day.
    def soft(v,scale): return float(50+49*np.tanh(v/scale)) if np.isfinite(v) else 50.
    slope=100*(z.SMA50/base.SMA50.iloc[-21]-1)
    plus=base.VCP_DIplus; minus=base.VCP_DIminus; adx=base.VCP_ADX.iloc[-1]
    parts={'均线排列':100*sum(checks)/7,'均线斜率':soft(slope,5),'RS20':soft(rel[20],10),'RS60':soft(rel[60],20),'RS120':soft(rel[120],35),'高低点结构':soft(100*(base.Low.tail(20).min()/base.Low.iloc[-40:-20].min()-1),10),'ADX/DMI':soft(np.sign(plus.iloc[-1]-minus.iloc[-1])*adx,30),'距52周高点':clip(100*bc/hi),'回调抗跌':soft(100*(bc/base.Close.tail(20).max()-1)-100*(aligned.bench.tail(20).iloc[-1]/aligned.bench.tail(20).max()-1),8)}
    tw=[15,15,15,15,10,10,10,5,5]; trend=sum(v*w for v,w in zip(parts.values(),tw))/100
    scores={'趋势':trend,'相对强度':rs,'波动收缩':contraction,'成交量':volume,'价格结构':structure}
    total=sum(weights[k]*scores[k] for k in scores)/sum(weights.values()) if sum(weights.values())>0 else np.nan
    shape=(contraction*0.45+volume*.30+structure*.25)
    stop=support-atr_buffer*float(z.ATR) if last else np.nan
    risk=100*(c-stop)/c if last else np.nan; dist=100*(c/pivot-1) if last else np.nan
    trend_ok=sum(checks)>=min_checks and rel[60]>min_rs and c>x.SMA50
    setup_checks={'趋势模板':sum(checks)>=min_checks and c>x.SMA50,'相对强度':rel[60]>min_rs,'有效收缩及支撑':bool(fresh and len(pairs)>=min_pairs and last['depth']<=max_depth),'缩量':dry<=max_dry,'ATR/布林带收缩':atr_ratio<max_vol_ratio and bbw_ratio<max_vol_ratio,'形态分':shape>=min_shape}; setup=all(setup_checks.values())
    crossed=bool(last and p.Close<=pivot and c>pivot); confirmed=bool(crossed and x.RVOL>=min_rvol)
    risk_ok=bool(last and stop>0 and 0<risk<=max_stop and 0<=dist<=max_extension)
    allowed=market_ok or not require_market
    entry_checks={'趋势合格':trend_ok,'VCP形态合格':setup,'收盘突破':crossed,'突破放量':bool(x.RVOL>=min_rvol),'风险及追高限制':risk_ok,'大盘过滤':allowed}
    entry=sum(entry_checks.values())/len(entry_checks)*100
    if last and c<support: status='形态失效'
    elif setup and confirmed and risk_ok and allowed: status='突破确认'
    elif setup and c>pivot: status='突破未确认/已离开买点'
    elif setup and -3<=dist<=0: status='接近Pivot'
    elif setup: status='形态观察'
    else: status='未达条件'
    return {'price':c,'change':100*(c/p.Close-1),'trend':scores['趋势'],'rs':rs,'shape':shape,'entry':entry,'total':total,'scores':scores,'checks':checks,'entry_checks':entry_checks,'rel':rel,'pairs':pairs,'pivot':pivot,'support':support,'stop':stop,'risk':risk,'dist':dist,'target':c+3*(c-stop) if last and c>stop else np.nan,'status':status,'dry':dry,'atr_ratio':atr_ratio,'bbw_ratio':bbw_ratio,'date':d.index[-1],'data':d,'setup':setup,'setup_checks':setup_checks,'trend_parts':parts}

def position(entry,stop,capital,risk_pct):
    if not (entry>stop>0 and capital>0 and risk_pct>0): return 0
    return max(0,int(min(capital/entry,capital*risk_pct/100/(entry-stop))))

class SetupTracker:
    """Track a completed setup, using only observations available on each bar."""
    def __init__(self, wait=10):
        self.wait=wait; self.active=None; self.age=0; self.used=set()
    def step(self, r, bar, previous_close, params):
        # Existing setups are evaluated before considering a newly formed setup.
        state='寻找形态'; event=None
        if self.active is not None:
            self.age+=1; a=self.active
            if bar.Low<a['support'] or self.age>self.wait:
                self.active=None; state='形态失效/到期'
            elif previous_close<=a['pivot']<bar.Close:
                event=a; self.active=None; state='突破待验证'
            elif bar.Close>a['pivot']:
                self.active=None; state='已离开买点'
        if self.active is None and event is None and r['setup'] and r['pairs'] and bar.Close<=r['pivot'] and bar.Low>=r['support']:
            key=tuple((p['high_date'],p['low_date']) for p in r['pairs'])
            if key not in self.used:
                self.used.add(key); self.active={k:r[k] for k in ('pivot','support','stop','pairs','shape','setup_checks')}; self.active['locked']=r['date']; self.age=0; state='形态锁定'
        if self.active is not None and state=='寻找形态': state='等待突破'
        out=dict(r); a=event or self.active
        if a:
            out.update(a); out['dist']=100*(bar.Close/a['pivot']-1); out['risk']=100*(bar.Close-a['stop'])/bar.Close; out['target']=bar.Close+3*(bar.Close-a['stop']); out['setup']=True
        else: out['setup']=False
        out['tracker_state']=state; out['setup_age']=self.age if a else None
        if event:
            allowed=r['entry_checks']['大盘过滤']; risk=out['risk']; dist=out['dist']
            gates={'趋势合格':r['entry_checks']['趋势合格'],'VCP形态合格':True,'收盘突破':True,'突破放量':bool(bar.RVOL>=params.get('min_rvol',1.5)),'风险及追高限制':bool(event['stop']>0 and 0<risk<=params.get('max_stop',8) and 0<dist<=params.get('max_extension',3)),'大盘过滤':allowed}
            out['entry_checks']=gates; out['entry']=100*sum(gates.values())/len(gates); out['status']='突破确认' if all(gates.values()) else '突破未确认/已离开买点'
        else:
            out['status']='接近Pivot' if a and -3<=out['dist']<=0 else '形态观察' if a else '未达条件'; out['entry_checks']=dict(r['entry_checks'],**{'收盘突破':False,'VCP形态合格':bool(a)}); out['entry']=100*sum(out['entry_checks'].values())/len(out['entry_checks'])
        return out,event


def tracked_latest(raw, benchmark, params, market_ok=True, wait=10):
    d=indicators(raw); tracker=SetupTracker(wait); result=None
    # Replay recent completed sessions; an expired historical setup cannot be resurrected
    # within this replay window. Longer-lived duplicate suppression is session-local.
    for i in range(max(251,len(d)-max(2*wait+5,30)),len(d)):
        z=d.iloc[max(0,i-320):i+1]; date=z.index[-1]
        try: r=evaluate(z,benchmark.loc[:date],prepared=True,market_ok=market_ok,**params)
        except ValueError: continue
        result,_=tracker.step(r,z.iloc[-1],z.Close.iloc[-2],params)
    if result is None: raise ValueError('历史不足，无法追踪形态')
    # A completed breakout is not an active setup for the next session.
    active=dict(result); active['setup']=tracker.active is not None
    if tracker.active is not None: active.update(tracker.active)
    return result,active
