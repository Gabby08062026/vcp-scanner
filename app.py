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


import numpy as np
import pandas as pd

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


import math
import html
import re
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas_market_calendars as mcal

st.set_page_config(page_title='VCP Pro 6.5.3', layout='wide', page_icon='📈')
st.markdown("""<style>
.block-container{max-width:980px;padding:2.6rem .75rem 1.5rem} [data-testid="stVerticalBlock"]{gap:.5rem} .vsummary>div{padding:5px!important} .vsummary b{font-size:19px!important} .vcard{border:1px solid #dce2e8;border-radius:14px;padding:13px;margin:0 0 4px;background:var(--secondary-background-color);color:var(--text-color)} .vhead{display:flex;align-items:center;justify-content:space-between;gap:8px}.vname{font-size:17px;font-weight:750}.vmuted{font-size:12px;opacity:.72}.vprice{font-size:23px;font-weight:750;text-align:right;font-variant-numeric:tabular-nums}.vgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:10px 0}.vtrack{height:5px;background:#9299a333;border-radius:5px;overflow:hidden}.vtrack i{display:block;height:100%;border-radius:5px}.vfoot{display:flex;justify-content:space-between;gap:5px;font-size:12px;flex-wrap:wrap}.vsummary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin:8px 0}.vsummary>div{border:1px solid #dce2e8;border-radius:10px;padding:8px;text-align:center}.vsummary b{display:block;font-size:21px}.vcard svg{width:75px;height:35px;flex-shrink:0} @media(max-width:640px){.vprice{font-size:19px}.vname{font-size:15px}.vcard{padding:10px}.vgrid{gap:5px}.vcard svg{width:55px}}
</style>""",unsafe_allow_html=True)
st.markdown('## VCP Pro 6.5.3')
st.caption('日线选股 · 关键价位与交易计划 · CT · Yahoo Finance 非保证实时')
POOLS={'大盘':'QQQ SPY IWM TQQQ UPRO SOXL NVDL','科技巨头':'NVDA MSFT GOOGL AMZN META AAPL TSLA','半导体':'AVGO AMD TSM MU INTC MRVL ASML AMAT LRCX KLAC ARM QCOM','光通信':'AXTI AAOI COHR CRDO GLW LITE CIEN ANET','AI 云计算':'NBIS CRWV ORCL PLTR DELL HPE SMCI','存储':'SNDK STX WDC','医药':'XLV LLY NVO SMMT ABBV UNH AMGN MRK','防御':'KO WMT COST PG PEP','电力与数据中心':'VRT ETN GEV CEG VST PWR','网络安全':'PANW CRWD FTNT','能源':'XOM CVX COP SLB','金融':'JPM GS MS V MA','工业与航天':'CAT GE RTX RKLB','核能高波动':'OKLO SMR','软件':'CRM NOW ADBE SNOW','AI医疗':'TEM'}
SECTORS={'XLK':'科技','SOXX':'半导体','XLV':'医药','XLF':'金融','XLE':'能源','XLU':'公用事业','XLP':'必需消费','XLY':'可选消费','XLI':'工业','XLC':'通信','XLRE':'房地产','XLB':'原材料'}
NY='America/New_York'
CT='America/Chicago'
NAMES=dict(zip('QQQ SPY IWM NVDA MSFT GOOGL AMZN META AAPL TSLA AVGO AMD TSM MU INTC MRVL AXTI AAOI COHR CRDO GLW NBIS CRWV ORCL SNDK STX WDC XLV LLY NVO SMMT KO WMT COST'.split(),'纳指ETF 标普ETF 罗素ETF 英伟达 微软 谷歌 亚马逊 Meta 苹果 特斯拉 博通 超威 台积电 美光 英特尔 迈威尔 AXT 应用光电 相干 Credo 康宁 Nebius CoreWeave 甲骨文 闪迪 希捷 西部数据 医疗ETF 礼来 诺和诺德 Summit 可口可乐 沃尔玛 好市多'.split()))
NAMES.update({'ASML':'阿斯麦','AMAT':'应用材料','LRCX':'泛林','KLAC':'科磊','ARM':'安谋','QCOM':'高通','LITE':'Lumentum','CIEN':'Ciena','ANET':'Arista','PLTR':'Palantir','DELL':'戴尔','HPE':'慧与','SMCI':'超微电脑','ABBV':'艾伯维','UNH':'联合健康','AMGN':'安进','MRK':'默沙东','PG':'宝洁','PEP':'百事','VRT':'Vertiv','ETN':'伊顿','GEV':'GE Vernova','CEG':'Constellation Energy','VST':'Vistra','PWR':'Quanta Services','PANW':'Palo Alto Networks','CRWD':'CrowdStrike','FTNT':'Fortinet','XOM':'埃克森美孚','CVX':'雪佛龙','COP':'康菲石油','SLB':'斯伦贝谢','JPM':'摩根大通','GS':'高盛','MS':'摩根士丹利','V':'Visa','MA':'万事达','CAT':'卡特彼勒','GE':'GE航空','RTX':'RTX','RKLB':'Rocket Lab','OKLO':'Oklo','SMR':'NuScale','CRM':'赛富时','NOW':'ServiceNow','ADBE':'Adobe','SNOW':'Snowflake','TEM':'Tempus AI'})

EXTRA={'趋势':15,'相对强度':15,'VCP结构':15,'成交量':12,'ATR':8,'布林带':8,'价格结构':7,'突破量比':5,'VWAP':5,'MACD':4,'RSI':3,'板块强弱':3}
SECTOR_ETF={'科技巨头':'XLK','半导体':'SOXX','光通信':'XLK','AI 云计算':'XLK','存储':'SOXX','医药':'XLV','防御':'XLP','大盘':'SPY'}
SECTOR_ETF.update({'电力与数据中心':'XLI','网络安全':'XLK','能源':'XLE','金融':'XLF','工业与航天':'XLI','核能高波动':'XLU','软件':'XLK','AI医疗':'XLV'})

def extended_indicators(raw):
    d=indicators(raw); c=d.Close; h=d.High; l=d.Low; v=d.Volume
    up=h.diff(); down=-l.diff(); plus=up.where((up>down)&(up>0),0.); minus=down.where((down>up)&(down>0),0.)
    d['DI+']=100*plus.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/d.ATR.replace(0,np.nan)
    d['DI-']=100*minus.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/d.ATR.replace(0,np.nan)
    dx=100*(d['DI+']-d['DI-']).abs()/(d['DI+']+d['DI-']).replace(0,np.nan)
    d['ADX']=dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d['OBV']=(np.sign(c.diff()).fillna(0)*v).cumsum()
    tp=(h+l+c)/3; mf=tp*v; pos=mf.where(tp.diff()>0,0).rolling(14).sum(); neg=mf.where(tp.diff()<0,0).rolling(14).sum()
    d['MFI']=100*pos/(pos+neg).replace(0,np.nan)
    return d

def cycle_summary(raw):
    d=extended_indicators(raw)
    if len(d)<55: return None
    z=d.iloc[-1]; vals=[z.Close,z.EMA20,z.EMA50,z.MACDhist,z.RSI,d.EMA20.iloc[-6]]
    if not np.isfinite(vals).all(): return None
    score=20*sum([z.Close>z.EMA20,z.EMA20>z.EMA50,z.EMA20>d.EMA20.iloc[-6],z.MACDhist>0,z.RSI>50])
    return score, '偏多' if score>=80 else '偏弱' if score<=20 else '中性',z.RSI,z.ADX

def sector_of(t): return next((g for g,v in POOLS.items() if t in v.split()),'自选')
def stamp_ct(t): return t.tz_convert(CT).strftime('%m/%d %H:%M CT') if t is not None else '无行情'
def spark(s, col):
    if s is None or len(s)<2: return ''
    v=s.Close.tail(48).to_numpy(dtype=float); lo,hi=v.min(),v.max(); y=32-29*(v-lo)/max(hi-lo,1e-9)
    pts=' '.join(f'{i*96/(len(v)-1):.1f},{a:.1f}' for i,a in enumerate(y))
    return f'<svg viewBox="0 0 96 36" aria-label="真实盘中走势图"><polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/></svg>'

with st.sidebar:
    st.header('扫描设置')
    preset=st.selectbox('股票池',['全行业覆盖','重点观察','自定义板块'])
    defaults=['大盘','科技巨头','半导体','AI 云计算','光通信','存储','电力与数据中心','能源']
    groups=st.multiselect('板块',list(POOLS),default=list(POOLS) if preset=='全行业覆盖' else defaults,key='pool_'+preset)
    st.caption('全行业扫描请求较多，建议使用180秒以上刷新。')
    custom=st.text_input('添加股票代码（空格或逗号）')
    benchmark=st.selectbox('相对强度基准',['QQQ','SPY'])
    interval=st.selectbox('刷新间隔（秒）',[0,60,180,300,900],index=3)
    mode_live=st.selectbox('VCP策略模式',['自定义（原规则）','严格','标准','灵活'],index=0)
    weights=DEFAULT_WEIGHTS.copy()
    with st.expander('十二维综合评分权重'):
        extra_weights={k:st.slider(k,0,40,v,1,key='w_'+k) for k,v in EXTRA.items()}
    favorites=st.text_input('自选股票（用于快捷筛选）','QQQ NBIS AXTI AVGO')
    min_rvol=st.number_input('日线突破 RVOL',1.,5.,1.5,.1)
    max_depth=st.number_input('末次收缩最大 %',2.,20.,8.,.5)
    max_stop=st.number_input('最大止损 %',1.,15.,8.,.5)
    max_ext=st.number_input('最大追高 %',.5,10.,3.,.5)
    min_shape=st.slider('最低形态分',0,100,65)
    buffer=st.number_input('ATR 止损缓冲',0.,2.,.25,.05)
    require_market=st.toggle('启用大盘 SMA50 过滤',True)
    capital=st.number_input('研究账户金额 USD',0.,10000000.,10000.,500.)
    risk_pct=st.number_input('单笔风险 %',.1,2.,.5,.1)
    refresh_now=st.button('立即刷新盘中行情')
    retry_daily=st.button('重试日线数据（含SNDK）')
fav=[t for t in favorites.upper().replace(',',' ').split() if re.fullmatch(r'[A-Z0-9.^=-]{1,12}',t)]
symbols=[t for t in dict.fromkeys(' '.join(POOLS[g] for g in groups).split()+custom.upper().replace(',',' ').split()+fav) if re.fullmatch(r'[A-Z0-9.^=-]{1,12}',t)]
if len(symbols)>120: st.error('最多扫描120只；请减少股票数量。'); st.stop()
if not symbols or not sum(extra_weights.values()): st.warning('请选择股票并设置非零权重。'); st.stop()

@st.cache_data(ttl=300,show_spinner=False,max_entries=12)
def daily(tickers, expected, period="2y"):
    import yfinance as yf
    try: raw=yf.download(list(tickers),period=period,interval='1d',auto_adjust=False,group_by='ticker',threads=True,progress=False,timeout=15)
    except Exception: raw=pd.DataFrame()
    out={}; today=pd.Timestamp.now(tz=NY).date()
    for t in tickers:
        try:
            d=raw[t].copy() if isinstance(raw.columns,pd.MultiIndex) else raw.copy()
            d.index=pd.DatetimeIndex(d.index).tz_localize(None).normalize()
            d=d[d.index<=pd.Timestamp(expected)].dropna(subset=['Open','High','Low','Close','Volume']).sort_index()
            if len(d)>=252: out[t]=d
        except (KeyError,ValueError,TypeError): continue
    priority=list(dict.fromkeys([x for x in ('SPY','QQQ',benchmark) if x in tickers]+list(tickers)))
    for t in [x for x in priority if x not in out or out[x].index[-1]!=pd.Timestamp(expected)][:5]:
        try:
            d=yf.Ticker(t).history(start=(pd.Timestamp(expected)-pd.DateOffset(years=2)).date().isoformat(),end=(pd.Timestamp(expected)+pd.Timedelta(days=1)).date().isoformat(),interval='1d',auto_adjust=False,timeout=10)
            d.index=pd.DatetimeIndex(d.index).tz_localize(None).normalize()
            d=d[d.index<=pd.Timestamp(expected)].dropna(subset=['Open','High','Low','Close','Volume']).sort_index()
            if len(d)>=252 and (t not in out or d.index[-1]>=out[t].index[-1]): out[t]=d
        except Exception: pass
    return out

@st.cache_data(ttl=120,show_spinner=False,max_entries=20)
def intraday(tickers,period='5d',interval='5m'):
    import yfinance as yf
    raw=yf.download(list(tickers),period=period,interval=interval,auto_adjust=False,group_by='ticker',threads=True,progress=False,timeout=15,prepost=False)
    out={}
    for t in tickers:
        try:
            d=raw[t].copy() if isinstance(raw.columns,pd.MultiIndex) else raw.copy()
            d=d.dropna(subset=['Open','High','Low','Close','Volume']).sort_index()
            idx=pd.DatetimeIndex(d.index)
            d.index=idx.tz_localize('UTC').tz_convert(NY) if idx.tz is None else idx.tz_convert(NY)
            d=d.between_time('09:30','15:59')
            if not d.empty: out[t]=d
        except (KeyError,ValueError,TypeError): continue
    for t in [x for x in tickers if x not in out][:2]:
        try:
            d=yf.Ticker(t).history(period=period,interval=interval,auto_adjust=False,timeout=8,prepost=False).dropna(subset=['Open','High','Low','Close','Volume'])
            idx=pd.DatetimeIndex(d.index); d.index=idx.tz_localize('UTC').tz_convert(NY) if idx.tz is None else idx.tz_convert(NY)
            d=d.between_time('09:30','15:59').sort_index()
            if not d.empty: out[t]=d
        except Exception: pass
    return out

def weekly(d):
    w=d.resample('W-FRI').agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna()
    # Exclude current calendar week even on Friday; conservative completion rule.
    today=pd.Timestamp.now(tz=NY).tz_localize(None).normalize()
    monday=today-pd.Timedelta(days=today.weekday())
    return w[w.index<monday]

def session_bars(d):
    if d is None or d.empty: return None
    return d[d.index.date==d.index[-1].date()]

def aggregate(d):
    s=session_bars(d)
    if s is None or s.empty: return None
    return pd.DataFrame({'Open':[s.Open.iloc[0]],'High':[s.High.max()],'Low':[s.Low.min()],'Close':[s.Close.iloc[-1]],'Volume':[s.Volume.sum()]},index=[pd.Timestamp(s.index[-1].date())])

def current_setup(d,b,now,market_ok,params):
    # Evaluate with a zero-volume placeholder after the last complete day so the engine's pre-signal setup uses all complete days.
    date=pd.Timestamp(now.date()); date=max(date,d.index[-1]+pd.Timedelta(days=1),b.index[-1]+pd.Timedelta(days=1))
    def extend(x):
        c=x.Close.iloc[-1]; return pd.concat([x,pd.DataFrame({'Open':[c],'High':[c],'Low':[c],'Close':[c],'Volume':[0.]},index=[date])])
    return evaluate(extend(d),extend(b),market_ok=market_ok,**params)

def same_time_rvol(d):
    s=session_bars(d)
    if s is None: return np.nan
    # Ignore the newest potentially unfinished bar, compare matching completed 5-minute slots across prior sessions.
    now=pd.Timestamp.now(tz=NY); s=s[s.index+pd.Timedelta(minutes=5)<=now]
    if s.empty: return np.nan
    cut=s.index[-1].time(); hist=d[d.index.date<s.index[-1].date()]
    hist=hist[hist.index.time<=cut]; totals=hist.groupby(hist.index.normalize()).Volume.sum(); counts=hist.groupby(hist.index.normalize()).Volume.count(); totals=totals[counts==len(s)]
    if len(totals)<2 or totals.mean()<=0: return np.nan
    return float(s.Volume.sum()/totals.mean())

def fmt(x): return f'{x:.2f}' if pd.notna(x) and np.isfinite(x) else '—'

def color(v): return '#16856a' if v>=80 else '#a77a18' if v>=60 else '#c24555'

def scores(r):
    for label,key in [('趋势','trend'),('VCP','shape'),('综合','total')]:
        v=r[key]; st.markdown(f'<div style="display:flex;justify-content:space-between;font-size:13px">{label}<b style="color:{color(v)}">{v:.0f}</b></div><div style="height:6px;background:#a0a0a033;border-radius:6px;margin-bottom:9px"><div style="height:6px;width:{max(0,min(100,v))}%;background:{color(v)};border-radius:6px"></div></div>',unsafe_allow_html=True)

def strategy_params(mode):
    p=dict(weights=weights,min_rvol=min_rvol,max_depth=max_depth,max_stop=max_stop,max_extension=max_ext,atr_buffer=buffer,require_market=require_market,min_shape=min_shape)
    presets={'严格':dict(min_pairs=3,min_checks=7,max_depth=5.,min_rvol=1.8,min_shape=80.,max_stop=5.,max_dry=.85,max_vol_ratio=1.,require_market=True),'标准':dict(min_pairs=2,min_checks=6,max_depth=8.,min_rvol=1.5,min_shape=65.,max_stop=8.,max_dry=.9,max_vol_ratio=1.05),'灵活':dict(min_pairs=2,min_checks=5,max_depth=12.,min_rvol=1.2,min_shape=55.,max_stop=10.,max_dry=1.,max_vol_ratio=1.15,min_rs=-5.)}
    p.update(presets.get(mode,{})); return p

def common_history(data, required, expected):
    required=list(dict.fromkeys(required))
    if any(t not in data or data[t].empty for t in required): return None, {}
    dates=data[required[0]].index
    for t in required[1:]: dates=dates.intersection(data[t].index)
    dates=dates[dates<=pd.Timestamp(expected)]
    if dates.empty: return None, {}
    end=dates.max()
    return end, {t:d.loc[:end].copy() for t,d in data.items() if not d.empty and d.index[0]<=end}

@st.cache_data(ttl=3600,show_spinner=False,max_entries=8)
def daily_analysis(data,symbols,benchmark,expected,market_ok,params):
    out={}; failures=[]
    for t in symbols:
        try:
            d=data[t]; b=data[benchmark]
            if d.index[-1]!=b.index[-1] or d.index[-1]!=pd.Timestamp(expected): raise ValueError('日线不同步或过期')
            close,r=tracked_latest(d,b,params,market_ok=market_ok)
            out[t]=(close,r,r['data'].iloc[-1])
        except Exception as e: failures.append(f'{t}: {e}')
    return out,failures

page=st.radio('页面',['看板','交易计划','个股详情','板块轮动','排行榜','回测','市场多空','交易成长'],horizontal=True,label_visibility='collapsed',key='page51')
if refresh_now: intraday.clear(); daily.clear(); daily_analysis.clear(); extended_quote.clear() if 'extended_quote' in globals() else None
if retry_daily: daily.clear(); daily_analysis.clear()

def sector_return(d,b,q,qb,sessions,expected,now,market_open,horizon):
    if d is None or b is None: return np.nan,np.nan,'缺少日线'
    def price(series,k):
        try:
            v=float(series.loc[k]); return v if np.isfinite(v) and v>0 else np.nan
        except (KeyError,TypeError,ValueError): return np.nan
    end=pd.Timestamp(expected); dates=pd.DatetimeIndex(sessions).tz_localize(None).normalize()
    n=1 if horizon=='当日' else int(horizon[:-1])
    if horizon=='当日' and market_open and q is not None and qb is not None:
        today=pd.Timestamp(now.date()); prior=dates[dates<today]
        if len(prior):
            def complete(x):
                x=x[(x.index.date==now.date())&(x.index+pd.Timedelta(minutes=5)<=now)]
                return x.Close
            a,bq=complete(q),complete(qb)
            if len(a) and len(bq) and a.index[-1]==bq.index[-1] and 0<=(now-a.index[-1]-pd.Timedelta(minutes=5)).total_seconds()<=900:
                vals=[float(a.iloc[-1]),float(bq.iloc[-1]),price(d.Close,prior[-1]),price(b.Close,prior[-1])]
                if np.isfinite(vals).all() and min(vals)>0:
                    x,y,c,e=vals; return 100*(x/c-1),100*((x/c)/(y/e)-1),stamp_ct(a.index[-1]+pd.Timedelta(minutes=5))+' 盘中'
    eligible=dates[dates<=end]
    if len(eligible)<=n or eligible[-1]!=end: return np.nan,np.nan,'交易日不足'
    base=eligible[-n-1]
    vals=[price(d.Close,end),price(b.Close,end),price(d.Close,base),price(b.Close,base)]
    if not np.isfinite(vals).all() or min(vals)<=0: return np.nan,np.nan,'指定日期缺失'
    x,y,c,e=vals
    return 100*(x/c-1),100*((x/c)/(y/e)-1),f'{end:%m/%d} 收盘'


def render_sectors(expected,now,market_open,schedule):
    st.subheader('板块轮动 · ETF价格表现')
    st.caption('盘中使用同一时刻的完整5分钟K线；休市使用最近完整交易日日线。相对收益不是资金净流入。')
    horizon=st.radio('周期',['当日','5日','20日','60日'],horizontal=True,key='sector_horizon')
    tickers=tuple(['SPY']+list(SECTORS)); rows=[]; tiles=[]
    try: data=daily(tickers,expected)
    except Exception: data={}; st.warning('日线获取失败，可使用左侧重试日线。')
    live={}
    if horizon=='当日' and market_open:
        try: live=intraday(tickers)
        except Exception: st.warning('盘中获取失败，使用完整日线参考。')
    # Long enough to locate exact trading-session endpoints, including holidays.
    dates=mcal.get_calendar('NYSE').schedule(start_date=now.date()-pd.Timedelta(days=150),end_date=now.date()).index
    for symbol,name in SECTORS.items():
        value,rel,label=sector_return(data.get(symbol),data.get('SPY'),live.get(symbol),live.get('SPY'),dates,expected,now,market_open,horizon)
        rows.append([name,symbol,value,rel,label]); shade=('#16856a' if value>=0 else '#c24555') if np.isfinite(value) else '#888888'
        alpha=min(.30,.07+abs(value)*.045) if np.isfinite(value) else .06
        display=f'{value:+.2f}%' if np.isfinite(value) else '缺数据'
        tiles.append(f'<div style="border-radius:9px;padding:9px;text-align:center;background:color-mix(in srgb,{shade} {alpha*100:.0f}%,transparent)"><span class="vmuted">{name} {symbol}</span><b style="display:block;color:{shade}">{display}</b><span class="vmuted">{label}</span></div>')
    st.markdown('<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px">'+''.join(tiles)+'</div>',unsafe_allow_html=True)
    df=pd.DataFrame(rows,columns=['板块','ETF','涨跌幅%','相对SPY%','行情时间'])
    st.caption(f'有效数据 {df["涨跌幅%"].notna().sum()}/{len(df)} · 最近完整日线 {expected}；盘中缺失则回退至该日收盘。')
    # Never rank mixed intraday and closing snapshots together.
    for label,part in df.groupby('行情时间',sort=False):
        good=part.dropna(subset=['相对SPY%']).sort_values('相对SPY%',ascending=False)
        if not good.empty:
            st.markdown(f'**{label} · 相对强弱排名**')
            st.dataframe(good.round(2),hide_index=True)
            st.write('领先：'+' · '.join(f'{r.板块} {r["相对SPY%"]:+.2f}%' for _,r in good.head(3).iterrows()))
    missing=df[df['涨跌幅%'].isna()]
    if not missing.empty: st.dataframe(missing[['板块','ETF','行情时间']],hide_index=True)
    st.caption('不同时间的数据分别排名；缺失数据不填零。')

@st.fragment(run_every=(interval or None) if page!='回测' else None)
def quote_snapshot(d, q, now, schedule):
    """Price and return refer to the same exchange session; no guessed close."""
    days=schedule[schedule.market_open<=now]
    if days.empty: return np.nan,None,np.nan,'无交易日',False
    row=days.iloc[-1]; day=pd.Timestamp(days.index[-1]).normalize(); closed=now>=row.market_close
    prior=days.index[-2] if len(days)>1 else None
    base=float(d.loc[prior,'Close']) if prior is not None and prior in d.index else np.nan
    if closed and day in d.index:
        price=float(d.loc[day,'Close']); stamp=row.market_close; source='日线收盘'; official=True
    elif q is not None and not q.empty and q.index[-1].date()==day.date():
        price=float(q.Close.iloc[-1]); stamp=min(q.index[-1]+pd.Timedelta(minutes=5),row.market_close); source='收盘分钟参考（非正式收盘）' if closed else '盘中完整5分钟'; official=False
    else:
        return np.nan,None,np.nan,'当日行情缺失',False
    change=100*(price/base-1) if np.isfinite(base) and base>0 else np.nan
    return price,stamp,change,source,official

def dashboard():
    now=pd.Timestamp.now(tz=NY); params=strategy_params(mode_live); tickers=tuple(dict.fromkeys([benchmark,'QQQ','SPY','^VIX']+symbols+list(SECTORS)))
    schedule=mcal.get_calendar('NYSE').schedule(start_date=now.date()-pd.Timedelta(days=14),end_date=now.date())
    completed=schedule[schedule.market_close+pd.Timedelta(minutes=20)<=now]
    expected=completed.index[-1].date().isoformat()
    today_schedule=schedule.loc[schedule.index.date==now.date()]
    market_open=not today_schedule.empty and today_schedule.market_open.iloc[0]<=now<today_schedule.market_close.iloc[0]
    if page=='交易成长':
        render_journal(); return
    if page=='市场多空':
        render_market_research(expected,now,market_open); return
    if page=='回测':
        render_backtest(expected); return
    if page=='交易计划':
        render_plan(expected, now, market_open, params); return
    if page=='板块轮动':
        render_sectors(expected,now,market_open,schedule); return
    try: data=daily(tickers,expected)
    except Exception as e: st.error(f'日线读取失败：{e}'); return
    try: live=intraday(tickers)
    except Exception as e: live={}; st.warning(f'盘中数据读取失败：{e}')
    required=list(dict.fromkeys([benchmark,'QQQ','SPY']))
    end, aligned=common_history(data,required,expected)
    sync=end is not None and end==pd.Timestamp(expected)
    if not sync:
        st.warning('基准日线未同步：仅显示历史分析，禁止新入场信号。')
        st.dataframe(pd.DataFrame([{'标的':t,'实际最新日线':str(data[t].index[-1].date()) if t in data else '缺失','预期日线':expected} for t in required]),hide_index=True)
    if end is None:
        st.info('没有共同日线，无法计算相对强度。以下仅显示可用行情；可在侧栏重试。')
        st.dataframe(pd.DataFrame([{'标的':t,'历史收盘':float(d.Close.iloc[-1]),'日期':str(d.index[-1].date())} for t,d in data.items()]),hide_index=True)
        return
    raw_daily=data; data=aligned; expected=end.date().isoformat()
    market_rows={t:(float(data[t].Close.iloc[-1]),float(data[t].Close.tail(50).mean())) for t in ['QQQ','SPY']}
    market_ok=all(c>m for c,m in market_rows.values())
    st.caption('大盘过滤依据：'+' · '.join(f'{t} {c:.2f} / SMA50 {m:.2f} ({"通过" if c>m else "未通过"})' for t,(c,m) in market_rows.items()))
    st.caption(f'策略模式：{mode_live} · 日线数据缓存5分钟，盘中默认5分钟刷新')
    st.caption(f'扫描时间 {now.tz_convert(CT):%m/%d %H:%M:%S} CT · 完整日线 {data[benchmark].index[-1]:%Y-%m-%d} · 大盘过滤 {"通过" if market_ok else "未通过"}')
    results={}; cached,failures=daily_analysis(data,tuple(symbols),benchmark,expected,market_ok,params)
    for t in symbols:
        try:
            if t not in cached: continue
            d=data[t]; b=data[benchmark]; close,r,z=cached[t]; q=regular_complete(live.get(t),now,5); s=session_bars(q)
            price,stamp,change,source,official=quote_snapshot(raw_daily[t],q,now,schedule)
            age=(now-stamp).total_seconds()/60 if stamp is not None else np.inf
            fresh=bool(sync and stamp is not None and stamp.date()==now.date() and 0<=age<=10 and market_open)
            rv=same_time_rvol(q) if not q.empty and stamp is not None and q.index[-1].date()==stamp.date() else np.nan; pivot=r['pivot']; stop=r['stop']; dist=100*(price/pivot-1) if pivot>0 else np.nan; risk=100*(price-stop)/price if price>0 else np.nan
            checks={'日线形态合格':r['setup'],'最新盘中数据':fresh,'价格突破枢轴':bool(0<dist<=params['max_extension']),'同时段量比达标':bool(rv>=params['min_rvol']),'风险距离合格':bool(stop>0 and 0<risk<=params['max_stop']),'大盘过滤':market_ok or not params['require_market']}
            entry=100*sum(checks.values())/len(checks) if fresh else np.nan
            if not fresh: status=source if not market_open else '行情未同步/非当前'
            elif pd.notna(r['support']) and s.Low.min()<r['support']: status='支撑失效'
            elif all(checks.values()): status='盘中突破候选'
            elif r['setup'] and -3<=dist<=0: status='接近突破'
            elif r['setup'] and dist>0: status='突破待确认'
            elif r['setup'] and s.High.max()>pivot and price<pivot: status='盘中跌回Pivot观察'
            elif r['setup']: status='形态观察'
            else: status='未达条件'
            vwap=float(((s.High+s.Low+s.Close)/3*s.Volume).sum()/s.Volume.sum()) if s is not None and s.Volume.sum()>0 else np.nan
            etf=data.get(SECTOR_ETF.get(sector_of(t),benchmark)); sector_rs=np.nan
            if etf is not None:
                aligned=pd.concat([d.Close,etf.Close],axis=1,join='inner').dropna()
                if len(aligned)>20: sector_rs=100*((aligned.iloc[-1,0]/aligned.iloc[-21,0])/(aligned.iloc[-1,1]/aligned.iloc[-21,1])-1)
            bounded=lambda a: float(np.clip(a,0,100)) if np.isfinite(a) else np.nan
            factors={'趋势':r['trend'],'相对强度':r['rs'],'VCP结构':bounded(35*len(r['pairs'])),'成交量':r['scores']['成交量'],'ATR':bounded(100*(1.5-r['atr_ratio'])),'布林带':bounded(100*(1.5-r['bbw_ratio'])),'价格结构':r['scores']['价格结构'],'突破量比':bounded(50*rv/params['min_rvol']),'VWAP':bounded(50+500*(price/vwap-1)) if vwap>0 else np.nan,'MACD':bounded(50+1000*z.MACDhist/z.Close),'RSI':bounded(z.RSI),'板块强弱':bounded(50+3*sector_rs)}
            if not fresh:
                factors['突破量比']=np.nan; factors['VWAP']=np.nan
            den=sum(extra_weights[k] for k,v in factors.items() if np.isfinite(v)); composite=sum(extra_weights[k]*v for k,v in factors.items() if np.isfinite(v))/den if den else np.nan
            results[t]=dict(source=source,official=official,analysis_date=d.index[-1].date(),sector_rs=sector_rs,factors=factors,composite=composite,coverage=den/sum(extra_weights.values()),vwap=vwap,z=z,r=r,close=close,price=price,stamp=stamp,change=change,rv=rv,status=status,entry=entry,checks=checks,risk=risk,dist=dist,fresh=fresh)
        except Exception as e: failures.append(f'{t}: {e}')
    if failures:
        with st.expander(f'未分析 {len(failures)} 只（数据缺失或不足）'): st.write('；'.join(failures))
    if not results: st.error('暂无可分析标的'); return
    def stat(label,value): return f'<div><span class="vmuted">{label}</span><b>{value}</b></div>'
    market_cards=[]
    for t in ['QQQ','SPY','^VIX']:
        q=regular_complete(live.get(t),now,5); px,ts,_,src,_=quote_snapshot(raw_daily.get(t,pd.DataFrame()),q,now,schedule); market_cards.append(stat(t,fmt(px)).replace('</div>',f'<span class="vmuted">{stamp_ct(ts)} · {src}</span></div>'))
    st.markdown('<div class="vsummary">'+''.join(market_cards)+'</div>',unsafe_allow_html=True)
    st.markdown('<div class="vsummary">'+stat('扫描',f'{len(results)}/{len(symbols)}')+stat('接近突破',sum(x['status']=='接近突破' for x in results.values()))+stat('突破候选',sum(x['status']=='盘中突破候选' for x in results.values()))+'</div>',unsafe_allow_html=True)
    st.caption('收盘优先采用日线Close；缺失时显示完整分钟参考，不视为正式收盘。历史评分与报价日期分别标注；非盘中有效行情不计算入场分。')
    if page=='看板':
        counts=[sum(lo<=x['r']['trend']<hi for x in results.values()) for lo,hi in [(80,101),(65,80),(45,65),(25,45),(0,25)]]
        labels=['强多','偏多','中性','偏弱','弱势']; colors=['#24785c','#72ad96','#b89a48','#cc7882','#ad3b50']
        dist_labels=''.join(f'<span style="color:{c};text-align:center;font-size:12px">{k} <b>{v}</b></span>' for k,v,c in zip(labels,counts,colors))
        dist_bars=''.join(f'<i style="flex:{v};background:{c}"></i>' for v,c in zip(counts,colors) if v)
        st.markdown(f'<div class="vcard"><div class="vmuted">自选池趋势分布 · 非做空信号</div><div style="display:flex;justify-content:space-between;margin:6px 0">{dist_labels}</div><div style="display:flex;height:6px;border-radius:5px;overflow:hidden">{dist_bars}</div></div>',unsafe_allow_html=True)
        group=st.pills('板块',['全部','自选']+list(POOLS),default='全部',label_visibility='collapsed') or '全部'
        sort=st.pills('排序',['综合','趋势','VCP','盘中入场','涨跌幅','板块强弱'],default='综合',label_visibility='collapsed') or '综合'; filt=st.multiselect('过滤状态',list(dict.fromkeys(x['status'] for x in results.values())),placeholder='全部状态',label_visibility='collapsed')
        def key(t):
            x=results[t]; v={'综合':x['composite'],'趋势':x['r']['trend'],'VCP':x['r']['shape'],'盘中入场':x['entry'],'涨跌幅':x['change'],'板块强弱':x['sector_rs']}[sort]; return v if pd.notna(v) else -1e9
        visible=[t for t in sorted(results,key=key,reverse=True) if (not filt or results[t]['status'] in filt) and (group=='全部' or (t in fav if group=='自选' else sector_of(t)==group))]
        pages=max(1,math.ceil(len(visible)/12)); pn=st.selectbox('页码',list(range(1,pages+1)),key='page_'+group+sort+str(filt))
        st.caption(f'{len(visible)}只 · 每页12只')
        for t in visible[(pn-1)*12:pn*12]:
            x=results[t]; r=x['r']
            if filt and x['status'] not in filt: continue
            if group!='全部' and (t not in fav if group=='自选' else sector_of(t)!=group): continue
            col='#16856a' if x['change']>=0 else '#c24555'; ch=f'{x["change"]:+.2f}%' if pd.notna(x['change']) else '—'
            bars=''
            for label,v in [('趋势',r['trend']),('VCP',r['shape']),('综合',x['composite']),('入场',x['entry'])]:
                c=color(v) if np.isfinite(v) else '#999'; width=max(0,min(100,v)) if np.isfinite(v) else 0
                bars+=f'<div><span class="vmuted">{label}</span> <b style="color:{c};font-size:13px">{fmt(v) if not np.isfinite(v) else round(v)}</b><div class="vtrack"><i style="width:{width}%;background:{c}"></i></div></div>'
            gap=x['dist']
            age_text=fmt((now-x['stamp']).total_seconds()/60) if x['stamp'] is not None else '—'
            q=session_bars(live.get(t)); name=html.escape(NAMES.get(t,'')); sym=html.escape(t)
            st.markdown(f'<div class="vcard"><div class="vhead"><div><div class="vname">{sym} {name}</div><div class="vmuted">{x["status"]}</div></div>{spark(q,col)}<div><div class="vprice">{fmt(x["price"])}</div><div style="text-align:right;color:{col};font-size:13px">{ch}</div></div></div><div class="vgrid">{bars}</div><div class="vfoot"><span>Pivot {fmt(r["pivot"])}</span><span>相对Pivot {fmt(gap)}%</span><span>量比 {fmt(x["rv"])}</span></div><div class="vmuted">{stamp_ct(x["stamp"])} · {x["source"]} · 日线评分截至 {x["analysis_date"]} · 评分覆盖 {x["coverage"]:.0%} · 相对行业20日 {fmt(x["sector_rs"])}%</div></div>',unsafe_allow_html=True)
            with st.expander(f'{t} 展开分析'):
                st.caption(f'日线评分截至 {x["analysis_date"]}；报价来源：{x["source"]}。')
                st.write(' · '.join(('✓ ' if v else '✗ ')+k for k,v in x['checks'].items()) if x['fresh'] else '非有效盘中行情，入场条件不评估。')
                st.caption('形态状态：'+r.get('tracker_state','—')+' · 锁定日期：'+str(r.get('locked','—')))
                st.write('收缩幅度：'+(' / '.join(f'{p["depth"]:.1f}%' for p in r['pairs']) or '未识别'))
                st.write(f'ATR相对值 {fmt(r["atr_ratio"])} · 布林带相对值 {fmt(r["bbw_ratio"])} · VWAP {fmt(x["vwap"])}')
                st.dataframe(pd.DataFrame({'因子':list(x['factors']),'分数':list(x['factors'].values()),'权重':list(extra_weights.values())}).round(1),hide_index=True)
        rows=[{'代码':t,'状态':x['status'],'价格':x['price'],'时间':str(x['stamp']),'综合':x['composite'],'趋势':x['r']['trend'],'VCP':x['r']['shape'],'入场':x['entry'],'Pivot':x['r']['pivot'],'止损':x['r']['stop']} for t,x in results.items()]
        st.download_button('导出 CSV',pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig'),'vcp_scan.csv')
    if page=='个股详情':
        t=st.selectbox('股票',list(results)); x=results[t]; r=x['r']; st.subheader(f'{t} · {x["status"]}')
        period=st.radio('K线周期',['日线','周线','1分钟','5分钟','15分钟','30分钟','60分钟'],horizontal=True)
        if period=='日线': q=extended_indicators(data[t]).tail(160)
        elif period=='周线': q=extended_indicators(weekly(data[t])).tail(120)
        else:
            mapping={'1分钟':('5d','1m'),'5分钟':('5d','5m'),'15分钟':('5d','15m'),'30分钟':('5d','30m'),'60分钟':('1mo','60m')}; p,i=mapping[period]
            try: q=extended_indicators(intraday((t,),p,i)[t]).tail(180)
            except Exception: q=None; st.warning('该周期暂时无数据')
        if q is not None and not q.empty:
            fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.75,.25],vertical_spacing=.04)
            fig.add_trace(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,name=period),row=1,col=1)
            for k in ['SMA20','SMA50','BBupper','BBlower']: fig.add_trace(go.Scatter(x=q.index,y=q[k],name=k,line=dict(width=1)),row=1,col=1)
            for k in ['pivot','stop']:
                if np.isfinite(r[k]): fig.add_hline(y=r[k],line_dash='dash',annotation_text=k,row=1,col=1)
            if period=='日线':
                for j,pair in enumerate(r['pairs'],1):
                    fig.add_trace(go.Scatter(x=[pair['high_date'],pair['low_date']],y=[pair['high'],pair['low']],mode='lines+markers+text',text=['',f'T{j} −{pair["depth"]:.1f}%'],textposition='bottom center',line=dict(color='#c28b28',width=2),name=f'T{j}'),row=1,col=1)
            fig.add_trace(go.Bar(x=q.index,y=q.Volume,name='成交量'),row=2,col=1)
            fig.update_layout(height=460,margin=dict(l=5,r=5,t=10,b=5),xaxis_rangeslider_visible=False,legend=dict(orientation='h',y=-.15)); st.plotly_chart(fig,use_container_width=True)
            z=q.iloc[-1]; st.dataframe(pd.DataFrame({'指标':['ATR14','ATR%','布林带宽%','RSI14','MACD柱','RVOL（同周期）'],'数值':[z.ATR,z['ATR%'],z.BBW,z.RSI,z.MACDhist,z.RVOL]}).round(3),hide_index=True)
        with st.expander('扩展指标与多周期共振'):
            if q is not None and not q.empty:
                z=q.iloc[-1]; st.dataframe(pd.DataFrame({'指标':['ADX14','DI+','DI-','OBV','MFI14'],'数值':[z.ADX,z['DI+'],z['DI-'],z.OBV,z.MFI]}).round(2),hide_index=True)
            st.caption('仅使用已完成的分钟线及周线。趋势评分为五项条件满足度，不代表胜率。')
            if st.toggle('计算多周期矩阵',key='matrix_'+t):
                rows=[]
                for label,per,iv,mins in [('1分钟','5d','1m',1),('5分钟','5d','5m',5),('15分钟','5d','15m',15),('30分钟','5d','30m',30),('60分钟','1mo','60m',60),('日线',None,None,0),('周线',None,None,0)]:
                    try:
                        if label=='日线': frame=data[t]
                        elif label=='周线': frame=weekly(data[t])
                        else:
                            frame=intraday((t,),per,iv)[t]; frame=frame[frame.index+pd.Timedelta(minutes=mins)<=pd.Timestamp.now(tz=NY)]
                        a=cycle_summary(frame); rows.append([label,*a] if a else [label,None,'数据不足',None,None])
                    except Exception: rows.append([label,None,'获取失败',None,None])
                st.dataframe(pd.DataFrame(rows,columns=['周期','评分','方向','RSI','ADX']).round(1),hide_index=True)
        st.markdown('**盘中入场检查**');
        for k,v in x['checks'].items(): st.write(('✅ ' if v else '— ')+k)
        st.caption('盘中候选不是日线确认；日线确认：'+x['close']['status']+'（'+str(x['close']['date'].date())+'）')
        with st.expander('连续趋势评分依据'):
            st.dataframe(pd.DataFrame(list(r['trend_parts'].items()),columns=['维度','评分']).round(2),hide_index=True)
            st.write(r['setup_checks'])
        st.markdown('**日线形态与风险**'); st.write(f'收缩：'+(' / '.join(f'{p["depth"]:.1f}%' for p in r['pairs']) or '未识别'))
        for k,v in x['factors'].items():
            if np.isfinite(v): st.progress(v/100,text=f'{k} {v:.0f} · 权重 {extra_weights[k]/sum(extra_weights.values()):.0%}')
            else: st.caption(f'{k}：缺失')
        entry=x['price']; stop=r['stop']; R=entry-stop
        st.write(f'参考价 ${fmt(entry)} · 止损 ${fmt(stop)} · 风险 {fmt(x["risk"])}%')
        if np.isfinite(R) and R>0 and stop>0:
            st.write(f'2R ${fmt(entry+2*R)} · 3R ${fmt(entry+3*R)}'); st.write(f'参考股数：{position(entry,stop,capital,risk_pct) if x["status"]=="盘中突破候选" else 0}')
        with st.expander('已有持仓风险检查'):
            cost=st.number_input('实际入场价',min_value=0.,value=0.,key='cost_'+t)
            actual_stop=st.number_input('实际止损价',min_value=0.,value=0.,key='stop_'+t)
            if cost>actual_stop>0 and np.isfinite(entry):
                rr=(entry-cost)/(cost-actual_stop); st.write(f'当前 {rr:.2f}R（报价可能延迟）')
                st.write('触及止损参考' if entry<=actual_stop else '达到3R参考' if rr>=3 else '达到2R参考' if rr>=2 else '尚未触及预设目标')
                st.write(f'2R {fmt(cost+2*(cost-actual_stop))} · 3R {fmt(cost+3*(cost-actual_stop))}')
        st.caption('仅为研究参数，未回测验证。日线按交易所日历及收盘缓冲更新；行情缺失时不填假数据。自动刷新仅在网页会话活跃时运行。')

    if page=='排行榜':
        st.subheader('智能选股排行榜')
        st.caption('仅当前扫描池；非全市场发现。排名不等于入场信号。盘中榜单排除过期行情。')
        mode=st.selectbox('排行榜',['趋势最强','VCP形态','接近突破','相对强势（相对基准20日）','放量异动','均线回踩观察','风险与异常','缩量回调','板块龙头','综合机会','逆势抗跌','量价强弱代理'])
        ranked=[]
        for symbol,item in results.items():
            r=item['r']; d=data[symbol]; z=item['z']; price=item['price']; value=np.nan
            if mode=='趋势最强': value=r['trend']
            elif mode=='VCP形态': value=r['shape']
            elif mode=='接近突破' and item['fresh'] and r['setup'] and -5<=item['dist']<=0: value=-abs(item['dist'])
            elif mode.startswith('相对强势'): value=r['rel'][20]
            elif mode=='放量异动' and item['fresh']: value=item['rv']
            elif mode=='均线回踩观察' and item['fresh'] and r['trend']>=80 and price>=z.EMA20 and price<=z.EMA20*1.03: value=-100*abs(price/z.EMA20-1)
            elif mode=='风险与异常' and (not item['fresh'] or item['status'] in ['支撑失效','盘中跌回Pivot观察']): value=1
            elif mode=='逆势抗跌':
                a=pd.concat([d.Close.rename('s'),data[benchmark].Close.rename('b')],axis=1,join='inner').pct_change().tail(20).dropna(); down=a[a.b<0]
                if len(down)>=3: value=100*((1+down.s).prod()/(1+down.b).prod()-1)
            elif mode=='量价强弱代理':
                a=d.tail(21); signed=(np.sign(a.Close.diff())*a.Volume).iloc[1:]; den=a.Volume.iloc[1:].sum()
                if den>0: value=100*signed.sum()/den
            elif mode=='缩量回调' and r['trend']>=65 and r['dry']<.9: value=1-r['dry']
            elif mode=='板块龙头': value=item['sector_rs']
            elif mode=='综合机会' and item['fresh'] and r['setup']: value=item['composite']
            if np.isfinite(value): ranked.append({'代码':symbol,'名称':NAMES.get(symbol,''),'排序值':value,'趋势':r['trend'],'VCP':r['shape'],'状态':item['status'],'价格':price})
        if mode=='量价强弱代理': st.caption('过去20日方向成交量净额/总量，仅为OBV类代理，不能识别真实机构资金。')
        if mode=='逆势抗跌': st.caption('最近20日基准下跌交易日的相对累计收益，至少3个样本日。')
        if ranked:
            ranked=sorted(ranked,key=lambda a:(-a['排序值'],-a['趋势'],-a['VCP'],a['代码']))[:10]
            cards=[]
            for j,a in enumerate(ranked,1):
                cards.append(f'<div class="vcard"><div class="vhead"><b>{j}. {html.escape(a["代码"])} {html.escape(a["名称"])}</b><b>{fmt(a["价格"])}</b></div><div class="vfoot"><span>排序 {fmt(a["排序值"])}</span><span>趋势 {fmt(a["趋势"])}</span><span>VCP {fmt(a["VCP"])}</span></div><div class="vmuted">{html.escape(a["状态"])}</div></div>')
            st.markdown(''.join(cards),unsafe_allow_html=True)
        else: st.info('没有符合该榜单条件的股票。')
        if mode=='风险与异常' and failures: st.write(failures)
        with st.expander('财报日期查询（按需）'):
            symbol=st.selectbox('查询股票',list(results),key='earn_symbol')
            if st.button('查询财报',key='earn_button'):
                try:
                    import yfinance as yf
                    cal=yf.Ticker(symbol).calendar
                    st.session_state['earn_result']=(symbol,str(cal.get('Earnings Date','未提供')) if isinstance(cal,dict) else '未提供')
                except Exception: st.session_state['earn_result']=(symbol,'查询失败')
            if 'earn_result' in st.session_state: st.write(*st.session_state['earn_result'])
            st.caption('Yahoo 财报日期可能为估计值；未知不代表无财报风险，需核对公司公告。本版不自动阻止交易信号。')
def render_backtest(expected):
    st.subheader('历史回测 · 日线VCP')
    st.caption('回测页面暂停盘中刷新；只在点击运行时下载历史数据。次日开盘入场，同日双触发止损优先。批量为独立单股研究，不是组合资金曲线。')
    selection=st.radio('回测范围',['手动选股','全池分批'],horizontal=True)
    if selection=='手动选股': bt=st.multiselect('回测股票（可多选）',symbols,default=['NVDA'] if 'NVDA' in symbols else symbols[:1])
    else:
        batch=st.selectbox('股票池批次（每批4只）',list(range(1,math.ceil(len(symbols)/4)+1)))
        bt=symbols[(batch-1)*4:batch*4]; st.caption('本批：'+', '.join(bt))
    years=st.selectbox('历史范围（交易年）',[1,2,3,5],index=0)
    modes=st.multiselect('比较策略',['自定义（原规则）','严格','标准','灵活'],default=['自定义（原规则）'])
    hold=st.slider('最长持有交易日',5,60,20); target=st.slider('目标R',1.,5.,3.,.5); fee=st.number_input('每边交易成本（基点）',0,100,10)
    wait=st.slider('锁定后等待突破（交易日）',5,20,10)
    if st.button('运行历史回测'):
        if not bt or not modes: st.warning('请选择股票和模式。'); return
        if len(bt)*len(modes)>12: st.warning('每次最多12个股票×模式组合，请分批。'); return
        params={m:strategy_params(m) for m in modes}; result=[]; progress=st.progress(0)
        try: hist=daily(tuple(dict.fromkeys(bt+[benchmark,'QQQ','SPY'])),expected,'10y' if years==5 else '5y' if years>=3 else '3y')
        except Exception as e: st.error(f'历史行情读取失败：{e}'); return
        for t in bt:
            for m in modes:
                try:
                    tr,diag,reasons=backtest(hist[t],hist[benchmark],hist['QQQ'],hist['SPY'],params[m],years*252,hold,target,fee,diagnostics=True,wait=wait)
                    result.append((t,m,tr,diag,reasons,None))
                except Exception as e: result.append((t,m,pd.DataFrame(),{}, {},str(e)))
                progress.progress(len(result)/(len(bt)*len(modes)))
        st.session_state['bt52']=(years,hold,target,fee,wait,result)
    if 'bt52' in st.session_state:
        y,h,tr,f,w,result=st.session_state['bt52']; st.caption(f'上次运行：{y}年 · {h}日 · {tr}R · {f}bp · 等待{w}日；调整参数后请重新运行。')
        summary=[]
        for t,m,trade,diag,reasons,error in result:
            summary.append({'股票':t,'模式':m,'错误':error or '',**(stats(trade) or {'交易数':0,'胜率%':np.nan})})
        st.dataframe(pd.DataFrame(summary).round(2),hide_index=True)
        for t,m,trade,diag,reasons,error in result:
            with st.expander(f'{t} · {m} · {len(trade)}笔已平仓',expanded=len(result)==1):
                if error: st.error(error); continue
                st.caption('前段为旧规则同日漏斗（诊断参考）；形态锁定、等待、独立突破事件为新版状态追踪计数，二者不是连续漏斗。')
                st.dataframe(pd.DataFrame(list(diag.items()),columns=['阶段','次数']),hide_index=True)
                st.write('首个失败条件'); st.dataframe(pd.DataFrame(sorted(reasons.items(),key=lambda x:-x[1]),columns=['原因','次数']),hide_index=True)
                if trade.empty: st.info('没有已平仓交易，不能估计胜率。')
                else:
                    st.markdown('**按信号日市场环境分类**')
                    st.dataframe(pd.DataFrame([{'市场环境':k,**stats(v)} for k,v in trade.groupby('市场环境')]).round(2),hide_index=True)
                    eq=trade.set_index('出场日').R.cumsum(); st.line_chart(eq.rename('累计R')); st.line_chart((eq.cummax().clip(lower=0)-eq).rename('回撤R'))
                    st.dataframe(trade.round(3),hide_index=True); st.download_button('下载交易记录',trade.to_csv(index=False).encode('utf-8-sig'),f'{t}_backtest.csv',key=f'dl_{t}_{m}')
        st.caption('研究参数未验证；历史样本受幸存者偏差、复权、流动性、滑点与行情覆盖限制。')


def key_levels(d, bars, price):
    """Confirmed daily/intraday pivots grouped into ATR-scaled zones; not order-book data."""
    atr=float(d.ATR.iloc[-1]); tol=max(price*.002,atr*.25) if np.isfinite(atr) else price*.003
    points=[]; refs={}
    def add(v,label):
        if np.isfinite(v) and v>0: points.append((float(v),label))
    for frame,label,w in [(d.tail(120),'日线',3),(bars.tail(390),'5分钟',4)]:
        h=frame.High.to_numpy(); l=frame.Low.to_numpy()
        for i in range(w,len(frame)-w):
            if h[i]>max(h[i-w:i]) and h[i]>=max(h[i+1:i+w+1]): add(h[i],label+'高点')
            if l[i]<min(l[i-w:i]) and l[i]<=min(l[i+1:i+w+1]): add(l[i],label+'低点')
    for name,val in [('前完整日高',d.High.iloc[-1]),('前完整日低',d.Low.iloc[-1]),('52周高',d.High.tail(252).max()),('52周低',d.Low.tail(252).min()),('EMA20',d.EMA20.iloc[-1]),('EMA50',d.EMA50.iloc[-1]),('EMA200',d.EMA200.iloc[-1])]: refs[name]=float(val); add(val,name)
    w=weekly(d)
    if len(w):
        for name,val in [('上周高',w.High.iloc[-1]),('上周低',w.Low.iloc[-1])]: refs[name]=float(val); add(val,name)
    if len(bars):
        today=session_bars(bars); vol=today.Volume.sum()
        for name,val in [('当日高',today.High.max()),('当日低',today.Low.min()),('VWAP',((today.High+today.Low+today.Close)/3*today.Volume).sum()/vol if vol>0 else np.nan)]: refs[name]=float(val); add(val,name)
        opening=today[today.index.time<pd.Timestamp('10:00').time()]
        if len(opening)>=6:
            refs['ORB30高']=float(opening.High.max()); refs['ORB30低']=float(opening.Low.min())
        typical=(bars.High+bars.Low+bars.Close)/3
        bins=np.floor(typical/tol)*tol+tol/2
        profile=bars.Volume.groupby(bins).sum().sort_index()
        if len(profile) and profile.sum()>0:
            refs['估算POC']=float(profile.idxmax())
            # Contiguous approximate value area around POC.
            a=b=int(np.argmax(profile.to_numpy())); vals=profile.to_numpy(); total=vals[a]
            while total<.7*vals.sum() and (a>0 or b<len(vals)-1):
                if a>0 and (b==len(vals)-1 or vals[a-1]>=vals[b+1]): a-=1; total+=vals[a]
                else: b+=1; total+=vals[b]
            refs['估算VAL']=float(profile.index[a]); refs['估算VAH']=float(profile.index[b])
    groups=[]
    for v,label in sorted(points):
        if groups and v-groups[-1][0][0]<=tol: groups[-1].append((v,label))
        else: groups.append([(v,label)])
    zones=[dict(low=min(v for v,_ in g),high=max(v for v,_ in g),mid=float(np.median([v for v,_ in g])),touches=len(g),sources=' / '.join(sorted(set(n for _,n in g)))) for g in groups]
    sup=sorted([z for z in zones if z['high']<price],key=lambda z:-z['mid'])[:3]
    res=sorted([z for z in zones if z['low']>price],key=lambda z:z['mid'])[:3]
    return sup,res,refs


def trade_plan(entry,stop,capital,risk_pct,max_stop):
    if not (np.isfinite(entry) and np.isfinite(stop) and entry>stop>0): return None
    r=entry-stop; pct=100*r/entry
    return dict(entry=entry,stop=stop,risk_pct=pct,shares=position(entry,stop,capital,risk_pct) if pct<=max_stop else 0,targets=[entry+i*r for i in (1,2,3)])


def readable_chart(q,sup,res,plan=None,overlay='简洁（支撑/压力）',period='5分钟',price=None):
    q=q.dropna(subset=['Open','High','Low','Close']).sort_index().copy()
    if q.empty: raise ValueError('无有效K线')
    # Integer bar positions eliminate weekends, overnight and holiday gaps.
    x=np.arange(len(q)); labels=[(v.tz_convert(CT) if v.tzinfo else v).strftime('%m/%d %H:%M') if '分钟' in period else v.strftime('%Y-%m-%d') for v in q.index]
    lo=float(q.Low.min()); hi=float(q.High.max()); pad=max((hi-lo)*.12,hi*.002); lower=lo-pad; upper=hi+pad
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.78,.22],vertical_spacing=.035)
    fig.add_trace(go.Candlestick(x=x,open=q.Open,high=q.High,low=q.Low,close=q.Close,increasing_line_color='#16845c',decreasing_line_color='#c43e50',text=labels,hoverinfo='text+name+x+y',name='K线'),row=1,col=1)
    fig.add_trace(go.Bar(x=x,y=q.Volume,marker_color=np.where(q.Close>=q.Open,'#16845c','#c43e50'),text=labels,name='成交量'),row=2,col=1)
    hidden=[]; lines=[]
    for prefix,zones,col in [('S',sup,'#16845c'),('R',res,'#c43e50')]:
        for i,z in enumerate(zones,1):
            tag=f'{prefix}{i}'; mid=float(z['mid']); text=f'{tag} {mid:.2f}'
            if lower<=mid<=upper:
                fig.add_hrect(y0=max(lower,z['low']-pad*.05),y1=min(upper,z['high']+pad*.05),fillcolor=col,opacity=.12,line_width=0,row=1,col=1)
                lines.append((text,mid,col))
            else: hidden.append(text)
    if price is not None: lines.append((f'最新 {price:.2f}',price,'#3269bd'))
    if plan:
        for tag,v,col in [('入场',plan['entry'],'#3269bd'),('止损',plan['stop'],'#c43e50')]+[(f'TP{i}',v,'#16845c') for i,v in enumerate(plan['targets'],1)]:
            if lower<=v<=upper: lines.append((f'{tag} {v:.2f}',v,col))
            else: hidden.append(f'{tag} {v:.2f}')
    visible=sorted([(text,v,col) for text,v,col in lines if lower<=v<=upper],key=lambda a:a[1])
    # Keep labels outside candles, distribute labels vertically, preserve actual line position.
    gap=(upper-lower)*.065
    if len(visible)>12: visible=visible[:12]
    ys=[]
    for _,v,_ in visible: ys.append(max(v,ys[-1]+gap if ys else lower+gap/2))
    if ys and ys[-1]>upper-gap/2:
        ys[-1]=upper-gap/2
        for j in range(len(ys)-2,-1,-1): ys[j]=min(ys[j],ys[j+1]-gap)
    for (text,v,col),y in zip(visible,ys):
        fig.add_hline(y=v,line_color=col,line_dash='dot',line_width=1,row=1,col=1)
        fig.add_annotation(xref='paper',yref='y',x=1.01,y=y,text=text,showarrow=False,xanchor='left',font=dict(size=10,color=col),bgcolor='rgba(255,255,255,.9)')
        if abs(y-v)>gap*.1: fig.add_shape(type='line',xref='paper',yref='y',x0=1,x1=1.01,y0=v,y1=y,line=dict(color=col,width=1))
    # Labels outside chart below, no overlapping annotations on mobile.
    if overlay=='全部指标':
        for n,col in [(20,'#a97826'),(50,'#8160aa')]: fig.add_trace(go.Scatter(x=x,y=q.Close.ewm(span=n,adjust=False).mean(),name=f'EMA{n}（显示区间）',line=dict(color=col,width=1)),row=1,col=1)
    ticks=np.unique(np.linspace(0,len(q)-1,min(5,len(q)),dtype=int))
    fig.update_xaxes(rangeslider_visible=False,showspikes=True,spikemode='across',tickmode='array',tickvals=ticks,ticktext=[labels[i] for i in ticks],row=2,col=1)
    fig.update_xaxes(rangeslider_visible=False,showticklabels=False,row=1,col=1)
    fig.update_yaxes(range=[lower,upper],autorange=False,tickformat='.2f',side='left',row=1,col=1)
    fig.update_yaxes(rangemode='tozero',tickformat='.2s',side='right',row=2,col=1)
    fig.update_layout(height=450,margin=dict(l=42,r=104,t=45,b=15),showlegend=overlay=='全部指标',legend=dict(orientation='h',y=1.14),hovermode='closest',dragmode='pan',template='plotly_white')
    return fig,hidden

def regular_complete(raw, now, minutes):
    if raw is None or raw.empty: return pd.DataFrame()
    q=raw.copy().sort_index(); q=q[~q.index.duplicated(keep='last')]
    q=q[(q.Low>0)&(q.High>=q[['Open','Close','Low']].max(axis=1))&(q.Low<=q[['Open','Close']].min(axis=1))&(q.Volume>=0)]
    cal=mcal.get_calendar('NYSE').schedule(start_date=q.index[0].date(),end_date=q.index[-1].date())
    parts=[]
    for _,r in cal.iterrows():
        a,b=r.market_open,r.market_close
        if b<=a: continue
        z=q[(q.index>=a)&(q.index<b)].copy()
        ends=pd.DatetimeIndex([min(x+pd.Timedelta(minutes=minutes),b) for x in z.index])
        z=z[ends<=now]; parts.append(z)
    return pd.concat(parts).sort_index() if parts else q.iloc[:0]


def local_zones(raw,price,label,major=True):
    d=indicators(raw); atr=float(d.ATR.iloc[-1]); tol=max(price*.0005,atr*.22) if not major else max(price*.001,atr*.65)
    points=[]
    for w in (2,4,7):
        for x in swings(d,w,140):
            points.extend([(x['high'],str(x['high_date']),label+'高点'),(x['low'],str(x['low_date']),label+'低点')])
    # Deduplicate extrema discovered at multiple scales.
    points=list({(float(v),date,src) for v,date,src in points})
    for name in ('EMA20','EMA50'):
        points.append((float(d[name].iloc[-1]),'均线',name))
    groups=[]
    for v,date,src in sorted(points):
        if not np.isfinite(v) or v<=0: continue
        if groups and v-groups[-1][0][0]<=tol: groups[-1].append((v,date,src))
        else: groups.append([(v,date,src)])
    zones=[]
    for g in groups:
        v=[x[0] for x in g]; dates={x[1] for x in g if x[1]!='均线'}; sources={x[2] for x in g}
        zones.append(dict(low=min(v),high=max(v),mid=float(np.median(v)),touches=len(dates),sources=' / '.join(sorted(sources)),strength=min(100,20+12*len(dates)+8*len(sources))))
    if major: zones=[z for z in zones if abs(z['mid']-price)>=max(atr*.5,price*.001) and (z['touches']>=2 or 'EMA' in z['sources'])]
    return sorted([z for z in zones if z['high']<price],key=lambda z:-z['mid'])[:3],sorted([z for z in zones if z['low']>price],key=lambda z:z['mid'])[:3],atr


def extra_levels(d,q):
    out={}; z=d.tail(60); hi=float(z.High.max()); lo=float(z.Low.min())
    for f in (.236,.382,.5,.618,.786): out[f'60日区间回撤 {f:.3f}']=hi-(hi-lo)*f
    for i in range(max(1,len(d)-60),len(d)):
        a,b=d.iloc[i-1],d.iloc[i]
        if b.Low>a.High: low,high=float(a.High),float(b.Low); remaining=float(d.Low.iloc[i:].min()); unfilled=remaining>low
        elif b.High<a.Low: low,high=float(b.High),float(a.Low); remaining=float(d.High.iloc[i:].max()); unfilled=remaining<high
        else: continue
        if unfilled: out[f'未完全回补缺口 {d.index[i]:%m/%d} 下沿']=low; out[f'未完全回补缺口 {d.index[i]:%m/%d} 上沿']=high
    anchor=z.Low.idxmin(); a=d.loc[anchor:]; vol=a.Volume.sum()
    if vol>0: out[f'锚定VWAP（60日低点 {anchor:%m/%d}，日线估算）']=float((((a.High+a.Low+a.Close)/3)*a.Volume).sum()/vol)
    return out


def key_price_card(t, mode, price, sup, res, end, market_open, confirmed, direction):
    """Render existing structure scores without changing signal calculations."""
    esc=lambda x: html.escape(str(x),quote=True)
    def level(z, code, color):
        lo,hi=float(z['low']),float(z['high'])
        if not (np.isfinite(lo) and np.isfinite(hi)): return ''
        value=f'${lo:,.2f}' if abs(hi-lo)<0.005 else f'${lo:,.2f}–{hi:,.2f}'
        score=float(z['strength']); valid=np.isfinite(score); score=max(0,min(100,score)) if valid else 0
        label=f'{score:.0f}分' if valid else '暂无评分'
        return (f'<div class="kp-level"><div class="kp-row"><div class="kp-value"><b style="color:{color}">{esc(code)}</b> {esc(value)}</div>'
                f'<div class="kp-score" style="color:{color}">{label}</div></div>'
                f'<div class="kp-track" role="meter" aria-label="{esc(code)}结构评分" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{score:.0f}"><span style="width:{score:.2f}%;background:{color}"></span></div>'
                f'<div class="kp-note">距参考价 {100*(float(z["mid"])/price-1):+.2f}%</div></div>')
    upper=''.join(level(z,f'R{i}', '#B63D50') for i,z in reversed(list(enumerate(res[:3],1)))) or '<div class="kp-note">暂无可识别压力区</div>'
    lower=''.join(level(z,f'S{i}', '#28856B') for i,z in enumerate(sup[:3],1)) or '<div class="kp-note">暂无可识别支撑区</div>'
    status=('研究候选' if confirmed else '暂不入场') if market_open else '常规交易休市 · 仅供复盘'
    return f'<div class="kp-card"><div class="kp-name">{esc(t)} {esc(NAMES.get(t,""))} · {esc(mode)}</div><div class="kp-row kp-top"><strong class="kp-price">${price:,.2f}</strong><span class="kp-status">{esc(direction)} · {esc(status)}</span></div><div class="kp-note">Yahoo Finance · 完整K线结束 {esc(stamp_ct(end))} · CT</div><hr class="kp-divider">{upper}<div class="kp-current kp-row"><b>最新参考价格</b><strong>${price:,.2f}</strong></div>{lower}<div class="kp-note kp-footer">结构评分为启发式评分，并非支撑成功率或突破概率。行情不保证实时。</div></div>'


def flow_proxy(raw):
    """OHLCV estimates, never classified trades or institutional holdings."""
    x=indicators(raw); v=x.Volume.clip(lower=0); c=x.Close
    span=(x.High-x.Low).replace(0,np.nan)
    signed=((2*c-x.High-x.Low)/span).fillna(0).clip(-1,1)*v
    for n in (5,20,60):
        total=v.rolling(n,min_periods=n).sum().replace(0,np.nan)
        x[f'cost{n}']=(((x.High+x.Low+c)/3)*v).rolling(n,min_periods=n).sum()/total
        x[f'pressure{n}']=100*signed.rolling(n,min_periods=n).sum()/total
    x['momentum']=100*(c/c.shift(20)-1)
    x['zscore']=(c-c.rolling(20).mean())/c.rolling(20).std(ddof=0).replace(0,np.nan)
    x['proxy_delta']=signed
    return x


def render_flow_panel(d,live,price,fresh,t):
    st.markdown('### 资金成本与多周期动能 · 研究版')
    st.caption('日线使用最近完整交易日；盘中使用最新完整K线。全部为OHLCV代理指标，不是机构真实成本或逐笔CVD。')
    x=flow_proxy(d); a=x.iloc[-1]; s=session_bars(live)
    vol=s.Volume.sum(); vw=float((((s.High+s.Low+s.Close)/3)*s.Volume).sum()/vol) if vol>0 else np.nan
    cols=st.columns(3)
    cols[0].metric('当日VWAP估算',fmt(vw),f'{100*(price/vw-1):+.2f}% 价格偏离' if np.isfinite(vw) and vw>0 else None)
    cols[1].metric('20日成交成本估算',fmt(a.cost20))
    cols[2].metric('60日成交成本估算',fmt(a.cost60))
    cols=st.columns(3)
    cols[0].metric('20日累计买卖压力代理',fmt(a.pressure20)+'%')
    cols[1].metric('60日累计买卖压力代理',fmt(a.pressure60)+'%')
    cols[2].metric('20日价格动能',fmt(a.momentum)+'%')
    rsi=a.RSI; z=a.zscore
    st.write(f'日线 RSI {fmt(rsi)} · Z-score {fmt(z)} · '+('超卖观察（非买入）' if rsi<=30 or z<=-2 else '超买观察（非卖出）' if rsi>=70 or z>=2 else '未达到超买超卖阈值'))
    st.write('资金代理方向：'+('偏多' if a.pressure20>10 and a.momentum>0 else '偏空' if a.pressure20<-10 and a.momentum<0 else '混合／待确认')+'（阈值为研究设定，未经验证）')
    ds,dr,da=local_zones(d,price,'日线'); w=weekly(d)
    ws,wr,_=local_zones(w,price,'周线') if len(w)>=30 else ([],[],np.nan)
    rows=[]
    for label,zones,edge in [('第一防守线（日线）',ds,'low'),('右侧确认线（日线）',dr,'high'),('中线防守参考（周线）',ws,'low'),('中线阻力参考（周线）',wr,'high')]:
        if zones:
            val=float(zones[0][edge]); rows.append({'关键线':label,'价格':round(val,2),'距离现价%':round(100*(val/price-1),2),'依据':zones[0]['sources']})
    if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    if ds: st.write(f'防守：观察日线收盘是否跌破 ${ds[0]["low"]:.2f}；盘中触及不等于确认。')
    if dr: st.write(f'右侧：观察日线收盘是否站上 ${dr[0]["high"]:.2f}，再结合成交量和回踩。')
    if not fresh: st.warning('当前行情未通过时效检查，本模块仅供复盘。')
    with st.expander('资金代理历史曲线与公式'):
        st.line_chart(x[['pressure5','pressure20','pressure60']].tail(100))
        st.line_chart(x[['Close','cost20','cost60']].tail(100))
        st.caption('单根压力 = Volume × (2Close−High−Low)/(High−Low)，零振幅取0；累计压力 = 滚动压力总和/滚动成交量×100。成本 = 滚动典型价成交量加权均值；动能 = 20日收益率。不是主动成交方向，不能识别机构。')
        st.caption('防守线和右侧线复用原系统已确认摆动点及均线聚类；非猫姐或藤叔原始公式。')


def render_plan(expected,now,market_open,params):
    st.subheader('交易计划 · 支撑与压力')
    t=st.selectbox('分析股票',symbols,key='plan_symbol')
    mode=st.radio('交易周期',['日内交易','短线交易','波段交易'],horizontal=True)
    choices=['压力突破','支撑反弹'] if mode!='波段交易' else ['VCP突破','压力突破','支撑反弹']
    strat=st.radio('入场策略',choices,horizontal=True,key='strategy_'+mode)
    iv,period,minutes,label,limit,extension={'日内交易':('5m','5d',5,'5分钟',2.,.6),'短线交易':('30m','1mo',30,'30分钟',5.,1.5),'波段交易':('5m','5d',5,'日线',params['max_stop'],params['max_extension'])}[mode]
    try:
        data=daily(tuple(dict.fromkeys([t,benchmark,'QQQ','SPY'])),expected)
        if t not in data:
            st.warning(f'{t} 暂无足够日线历史，无法计算。请使用侧栏重试日线数据。'); return
        required=list(dict.fromkeys([t,benchmark,'QQQ','SPY']))
        daily_sync=all(k in data and data[k].index[-1]==pd.Timestamp(expected) for k in required)
        if not daily_sync:
            st.warning('日线不同步：以下仅供历史复盘，暂停新入场信号及执行仓位。')
            st.dataframe(pd.DataFrame([{'标的':k,'最新日线':str(data[k].index[-1].date()) if k in data else '缺失','预期交易日':expected} for k in required]),hide_index=True)
        d=extended_indicators(data[t]); b=data.get(benchmark)
        market_ok=daily_sync and all(data[k].Close.iloc[-1]>data[k].Close.tail(50).mean() for k in ['QQQ','SPY'])
        live=regular_complete(intraday((t,),period,iv).get(t),now,minutes)
        if live.empty: st.warning('暂无完整行情'); return
    except Exception as e: st.error(f'行情读取失败：{e}'); return
    stamp=live.index[-1]; cal=mcal.get_calendar('NYSE').schedule(start_date=stamp.date(),end_date=stamp.date()); end=min(stamp+pd.Timedelta(minutes=minutes),cal.market_close.iloc[0]); age=(now-end).total_seconds()/60
    price=float(live.Close.iloc[-1]); official_close=not market_open and now>=cal.market_close.iloc[0] and pd.Timestamp(stamp.date())==pd.Timestamp(expected) and data[t].index[-1]==pd.Timestamp(expected)
    if official_close: price=float(data[t].Close.iloc[-1])
    fresh=bool(market_open and stamp.date()==now.date() and 0<=age<=minutes+5)
    raw=data[t] if mode=='波段交易' else live
    if len(raw)<30: st.warning('所选周期有效K线不足'); return
    sup,res,atr=local_zones(raw,price,label)
    micro_s,micro_r,_=local_zones(raw,price,label,major=False)
    if not np.isfinite(atr) or atr<=0: st.warning('波动率数据不足'); return
    st.metric(t+' '+NAMES.get(t,''),f'${price:.2f}')
    st.caption('价格口径：日线收盘' if official_close else '价格口径：完整分钟线参考，非正式收盘')
    st.caption(f'Yahoo Finance · 最近完整{minutes}分钟K线结束 {stamp_ct(end)} · '+(f'距今 {age:.1f} 分钟（非逐笔实时）' if market_open else '常规交易已结束 / 尚未开始，仅供复盘'))
    if market_open and not fresh: st.warning('行情过期，暂停新信号。')
    # Build plans from levels known before the trigger bar, not from its own high/low.
    prior=raw.iloc[:-1] if mode!='波段交易' else raw
    prev=float(live.Close.iloc[-2]) if len(live)>1 else price
    ps,pr,prior_atr=local_zones(prior,prev,label)
    entry=stop=np.nan; trigger=False; setup=False
    if strat=='VCP突破' and daily_sync:
        _,r=tracked_latest(data[t],b,params,market_ok); entry=float(r['pivot']); stop=float(r['stop']); setup=bool(r['setup']); trigger=bool(prev<=entry<price)
    elif strat=='压力突破' and pr:
        entry=pr[0]['high']; stop=entry-1.25*prior_atr; setup=True; trigger=bool(prev<=entry<price)
    elif strat=='支撑反弹' and ps:
        entry=ps[0]['high']; stop=ps[0]['low']-.25*prior_atr; setup=True; trigger=bool(live.Low.iloc[-1]<=entry<price and price>live.Open.iloc[-1])
    rv=same_time_rvol(live) if minutes==5 else np.nan
    if minutes!=5:
        sess=session_bars(live); hist=live[live.index.date<sess.index[-1].date()]; hist=hist[hist.index.time<=sess.index[-1].time()]; gg=hist.groupby(hist.index.normalize()).Volume.agg(['sum','count']); gg=gg[gg['count']==len(sess)]; rv=float(sess.Volume.sum()/gg['sum'].mean()) if len(gg)>=2 and gg['sum'].mean()>0 else np.nan
    # Flag unusual provider volume, do not silently rewrite the raw bars.
    vols=live.Volume; med=vols.shift(1).rolling(30,min_periods=15).median(); unusual=(med>0)&(vols>20*med); vol_ok=not bool(unusual.any())
    if unusual.tail(100).any(): st.caption('成交量质量提示：存在超过前30根中位量20倍的柱，可能是集中成交或数据异常，原始值保留。')
    plan=trade_plan(entry,stop,capital,risk_pct,limit); actual=trade_plan(price,stop,capital,risk_pct,limit)
    ceiling=entry*(1+extension/100) if plan else np.nan
    if plan:
        ceiling=min(ceiling,stop/(1-limit/100)) if limit<100 else ceiling
        # First overhead structure must offer at least 1R at the selected fill.
        obstacles=[z['low'] for z in res if z['low']>entry]
        if obstacles: ceiling=min(ceiling,(min(obstacles)+stop)/2)
    feasible=bool(plan and ceiling>=entry and plan['risk_pct']<=limit)
    checks={'日线同步且完整':daily_sync,'常规交易时段且近期完整行情':fresh,'有效形态/价位':setup,'完整K线触发':trigger,'同时段量比达标':bool(np.isfinite(rv) and rv>=params['min_rvol']),'历史及最新成交量未触发异常标记':vol_ok,'大盘过滤':market_ok or not params['require_market'],'追高及风险限制':bool(actual and actual['shares']>0 and entry>0 and feasible and entry<=price<=ceiling)}
    confirmed=all(checks.values()); shown=actual if confirmed else plan
    st.markdown('### '+('BUY · 突破/反弹研究候选' if confirmed else 'WAIT · 暂不入场'))
    if not confirmed: st.caption('未通过：'+'、'.join(k for k,v in checks.items() if not v))
    st.dataframe(pd.DataFrame([{'检查条件':k,'状态':'通过' if v else '未通过'} for k,v in checks.items()]),hide_index=True,use_container_width=True)
    st.markdown('**中文技术简报**')
    trend=indicators(raw).iloc[-1]; direction='偏多' if trend.Close>trend.EMA20>trend.EMA50 else '偏空' if trend.Close<trend.EMA20<trend.EMA50 else '震荡或趋势不一致'
    st.write('当前结构：'+direction+'（均线启发式，非预测）')
    st.write('上涨情景：'+(f'收盘站上 ${res[0]["high"]:.2f} 后观察量价确认。' if res else '未识别可靠上方压力，不推测目标。'))
    st.write('下跌情景：'+(f'跌破 ${sup[0]["low"]:.2f} 后观察下一支撑，不自动做空。' if sup else '未识别可靠下方支撑，谨慎观察。'))
    st.write('震荡情景：支撑与压力之间反复波动时，等待完整K线确认。')
    with st.expander('微观价位（超短线参考）'):
        for title,zones in [('微观压力',micro_r),('微观支撑',micro_s)]:
            for i,z in enumerate(zones,1): st.write(f'{title}{i} ${z["low"]:.2f}–${z["high"]:.2f}')
    if feasible and not confirmed and daily_sync:
        selected=st.number_input('假设成交价（仅用于规划）',min_value=float(entry),max_value=float(ceiling),value=float(entry),format='%.4f',key='fill_'+t+mode+strat+str(stamp)) if ceiling-entry>0.0001 else entry
        shown=trade_plan(selected,stop,capital,risk_pct,limit)
    elif not feasible or not daily_sync: shown=None
    if sup: st.write(f'下方最近支撑 ${sup[0]["low"]:.2f}–${sup[0]["high"]:.2f}，距上沿 {100*(sup[0]["high"]/price-1):+.2f}%。若有效跌破下沿，观察下一支撑。')
    if res: st.write(f'上方最近压力 ${res[0]["low"]:.2f}–${res[0]["high"]:.2f}，距下沿 {100*(res[0]["low"]/price-1):+.2f}%。突破后仍需量价确认。')
    overlay=st.radio('图表显示',['简洁（支撑/压力）','交易计划','全部指标'],horizontal=True,key='plan_overlay')
    chart_period=st.selectbox('辅助查看K线周期（不改变交易策略）',list(dict.fromkeys([label,'1分钟','5分钟','15分钟','30分钟','60分钟','日线','周线'])),key='chart_period_'+mode)
    q=raw.tail(100); displayed=label
    if chart_period!=label:
        try:
            if chart_period=='日线': q=d.tail(100)
            elif chart_period=='周线': q=weekly(d).tail(65)
            else:
                n=int(chart_period.replace('分钟','')); v=f'{n}m'; hist='5d' if n<=15 else '1mo'; q=regular_complete(intraday((t,),hist,v).get(t),now,n).tail(100)
            if q.empty: raise ValueError('无完整K线')
            displayed=chart_period
        except Exception:
            q=raw.tail(100); st.warning('辅助周期暂不可用，显示策略周期。')
    fig,hidden=readable_chart(q,sup,res,shown if overlay!='简洁（支撑/压力）' and shown and shown['risk_pct']<=limit else None,overlay,displayed,price)
    if confirmed: fig.add_trace(go.Scatter(x=[len(q)-1],y=[float(q.Close.iloc[-1])],mode='markers+text',text=['BUY候选'],textposition='top center',marker=dict(symbol='triangle-up',size=12,color='#16845c'),name='BUY候选'),row=1,col=1) if mode!='波段交易' and displayed==label else None
    st.caption(f'{displayed} · 交易策略周期 {label} · 横轴为美国中部时间（分钟图） · 绿涨红跌 · 绿支撑红压力')
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'responsive':True,'scrollZoom':False})
    if hidden: st.caption('图外价位：'+' · '.join(hidden))
    st.markdown("""<style>
.kp-card{border:1px solid rgba(140,150,160,.35);border-radius:16px;padding:16px;margin:8px 0 14px;background:var(--background-color);color:var(--text-color);font-variant-numeric:tabular-nums}
.kp-name{font-size:17px;font-weight:750;margin-bottom:4px}.kp-row{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}.kp-top{margin:3px 0}.kp-price{font-size:32px;line-height:1.2}.kp-status{font-size:12px;opacity:.8;text-align:right}.kp-note{font-size:12px;opacity:.72;margin-top:4px}.kp-divider{border:0;border-top:1px solid rgba(140,150,160,.28);margin:14px 0}.kp-level{margin:12px 0}.kp-value{font-size:17px;font-weight:750}.kp-score{font-size:14px;font-weight:700;white-space:nowrap}.kp-track{height:7px;border-radius:5px;background:rgba(140,150,160,.18);overflow:hidden;margin-top:8px}.kp-track span{display:block;height:100%;border-radius:5px}.kp-current{background:var(--secondary-background-color);border-radius:9px;padding:12px;margin:16px 0;font-size:14px}.kp-current strong{font-size:23px;color:#397DC4}.kp-footer{margin-top:15px;line-height:1.5}@media(max-width:420px){.kp-card{padding:12px}.kp-value{font-size:15px}.kp-price{font-size:29px}.kp-current strong{font-size:20px}}
</style>"""+key_price_card(t,mode,price,sup,res,end,market_open,confirmed,direction),unsafe_allow_html=True)
    st.caption(f'资金成本及日线指标截至 {d.index[-1].date()}，盘中价位时间见上。')
    render_flow_panel(d,live,price,fresh and daily_sync,t)
    render_multi_levels(t,d,live,price,now)
    st.markdown('### 参考交易计划')
    if shown and setup and shown['risk_pct']<=limit:
        st.write(f'允许规划区间 ${entry:.2f}–${ceiling:.2f} · 计算基准 ${shown["entry"]:.2f} · 止损 ${shown["stop"]:.2f}')
        st.write(f'风险距离 {shown["risk_pct"]:.2f}% · 风险预算内股数 {shown["shares"] if confirmed else 0}（未确认不提供执行仓位）')
        for i,v in enumerate(shown['targets'],1): st.write(f'理论TP{i}（{i}R） ${v:.2f}')
        obstacles=[z for z in res if z['low']>shown['entry']]
        if obstacles: st.write(f'最近上方结构目标 ${obstacles[0]["low"]:.2f} · 到该压力约 {(obstacles[0]["low"]-shown["entry"])/(shown["entry"]-shown["stop"]):.2f}R（非预测）')
    else: st.warning('当前没有满足风险及上方空间要求的交易计划，不显示不适用的目标。')
    with st.expander('入场条件详情'):
        for k,v in checks.items(): st.write(('✅ ' if v else '未通过：')+k)
    if st.checkbox('显示 RSI / MACD 副图',key='osc_'+mode):
        z=indicators(raw).tail(100); st.line_chart(z[['RSI']]); st.line_chart(z[['MACD','MACDsignal','MACDhist']])
    if st.checkbox('加载更多关键价位 / VWAP / ORB / 黄金分割 / 缺口'):
        five=live if minutes==5 else regular_complete(intraday((t,),'5d','5m').get(t),now,5)
        _,_,refs=key_levels(d,five,price); refs.update(extra_levels(d,raw)); st.dataframe(pd.DataFrame(refs.items(),columns=['指标','价格']).round(2),hide_index=True)
        st.caption('VWAP及成交量分布为K线估算，不是逐笔数据；黄金分割采用60日区间。')
    if st.checkbox('查询盘前盘后（仅参考）'):
        try:
            e=extended_quote(t); st.write(e if e else '暂无可用盘前盘后数据')
        except Exception: st.warning('盘前盘后数据获取失败')
    with st.expander('已有持仓管理'):
        cost=st.number_input('实际成本',min_value=0.,key='p_cost_'+t); sl=st.number_input('初始止损',min_value=0.,key='p_sl_'+t); qty=st.number_input('持仓股数',min_value=0,step=1,key='p_qty_'+t); peak=st.number_input('持仓以来最高价（手动）',min_value=0.,key='p_peak_'+t)
        if cost>sl>0 and qty>0:
            rr=(price-cost)/(cost-sl); trailing=max(sl,peak-2*atr) if peak>=max(price,cost) else sl
            st.write(f'浮动盈亏 ${qty*(price-cost):.2f} · {rr:.2f}R · 移动止损参考 ${trailing:.2f}')
            st.write('行情非当前，暂停判断' if not fresh else 'STOP 触及参考止损' if price<=trailing else 'TP3' if rr>=3 else 'TP2' if rr>=2 else 'TP1' if rr>=1 else 'HOLD 观察')
    from urllib.parse import quote
    st.markdown(f'[在 TradingView 打开 {t}](https://www.tradingview.com/chart/?symbol={quote(t,safe="")})')
    st.caption('成交量异常时保守暂停新信号，原始成交量及VWAP估算仍可能受影响。')
    st.caption('研究用途；日内/短线策略尚未独立回测，不自动下单，止损可能因跳空和滑点失效。')

@st.cache_data(ttl=120,show_spinner=False,max_entries=20)
def extended_quote(t):
    import yfinance as yf
    q=yf.Ticker(t).history(period='5d',interval='5m',prepost=True,auto_adjust=False,timeout=10)
    if q.empty: return None
    q.index=q.index.tz_convert(NY); now=pd.Timestamp.now(tz=NY); q=q[q.index+pd.Timedelta(minutes=5)<=now]; cal=mcal.get_calendar('NYSE').schedule(start_date=now.date(),end_date=now.date())
    if q.empty or cal.empty: return None
    a,b=cal.market_open.iloc[0],cal.market_close.iloc[0]; q=q[(q.index.date==now.date())&((q.index<a)|(q.index>=b))]
    if q.empty: return None
    k=q.index[-1]; return f'{"盘前" if k<a else "盘后"}最近完整5分钟 ${q.Close.iloc[-1]:.2f} · {stamp_ct(k+pd.Timedelta(minutes=5))}（可能延迟，不用于常规盘信号）'

def research_series(raw):
    x=flow_proxy(raw); v=x.Volume.clip(lower=0); signed=x.proxy_delta
    x['pressure10']=100*signed.rolling(10).sum()/v.rolling(10).sum().replace(0,np.nan)
    x['cum60']=x.pressure5.rolling(60).sum()/5 # rolling sum of overlapping pressure; research only
    x['short_z']=(x.Close/x.Close.shift(5)-1)/(x.Close.pct_change().rolling(60).std()*np.sqrt(5)).replace(0,np.nan)
    x['mid_z']=(x.Close/x.Close.shift(20)-1)/(x.Close.pct_change().rolling(60).std()*np.sqrt(20)).replace(0,np.nan)
    return x


def research_state(x):
    a=x.iloc[-1]; p=x.pressure20; z=a.mid_z
    if not np.isfinite([a.short_z,z,p.iloc[-1],p.iloc[-4]]).all(): return '数据不足','未评级'
    rising=bool(p.iloc[-1]>p.iloc[-2]>p.iloc[-3]); prior=x.mid_z.iloc[-10:].min(); short_prior=x.short_z.iloc[-5:].min()
    state='累计压力代理连续改善' if rising else '累计压力代理未确认改善'
    # Independent experimental tier; not a reconstruction of proprietary levels.
    if prior<=-3: base=7; extreme=prior
    elif prior<=-2: base=4; extreme=prior
    elif short_prior<=-1.5: base=1; extreme=short_prior
    else: return state,'无超跌候选'
    recovered=bool(a.Close>x.EMA20.iloc[-1] and a.Close>x.High.iloc[-6:-1].max())
    return state,f'{base+int(rising)+int(rising and recovered)}级研究候选（'+('价格确认' if rising and recovered else '待确认')+'）'


def render_market_research(expected,now,market_open):
    st.subheader('市场多空量化监测中心')
    st.caption('独立OHLCV模型，非滕叔指标。NYSE及NASDAQ逐笔买力无授权数据，以SPY、QQQ、IWM作为指数代理；不代表交易所全市场。')
    ts=('SPY','QQQ','IWM'); data={}; live={}
    try: data=daily(ts,expected)
    except Exception: st.warning('日线不可用')
    try: live=intraday(ts)
    except Exception: st.warning('盘中行情不可用')
    rows=[]; series={}
    for t in ts:
        if t not in data: continue
        stale=data[t].index[-1]!=pd.Timestamp(expected)
        x=research_series(data[t]); a=x.iloc[-1]; state,tier=research_state(x); series[t]=x
        q=regular_complete(live.get(t),now,5); s=session_bars(q); power=np.nan
        if s is not None and not s.empty and market_open and s.index[-1].date()==now.date() and 0<=(now-s.index[-1]-pd.Timedelta(minutes=5)).total_seconds()<=600:
            v=s.Volume.tail(3).sum(); r=s.tail(3); power=100*((2*r.Close-r.High-r.Low)/(r.High-r.Low).replace(0,np.nan)).fillna(0).clip(-1,1).mul(r.Volume).sum()/v if v>0 else np.nan
        rows.append({'指数':t,'日线日期':str(data[t].index[-1].date()),'盘中压力%':power,'5日%':a.pressure5,'10日%':a.pressure10,'20日%':a.pressure20,'60日%':a.pressure60,'短动能Z':a.short_z,'中动能Z':a.mid_z,'状态':('历史·'+state) if stale else state,'独立评级':('历史·'+str(tier)) if stale else tier})
    if rows: st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,use_container_width=True)
    else: st.warning('无同步完整日线，暂停判断。')
    if series:
        t=st.selectbox('查看历史曲线',list(series)); x=series[t]; st.line_chart(x[['pressure5','pressure10','pressure20','pressure60']].tail(120)); st.line_chart(x[['short_z','mid_z']].tail(120))
        if all(t in series for t in ('SPY','QQQ')):
            p=pd.concat([series[t].pressure20.rename(t) for t in ('SPY','QQQ')],axis=1).dropna(); p['双指数累计压力代理']=p.mean(axis=1).rolling(60).sum(); st.line_chart(p[['双指数累计压力代理']].tail(180)); st.caption('双指数20日压力等权均值的60日滚动和，单位为百分点之和；不是纽纳原始累计买力。')
    with st.expander('原版阈值资料（手动输入，不与代理混用）',expanded=True):
        kind=st.selectbox('原版指标',['交易所实时买力','交易所中线多空','纽纳中线累计买力','SPY短线动能','QQQ短线动能','SPY中线动能','QQQ/罗素中线动能']); val=st.text_input('手动输入原版数值（留空不判断）'); prev=st.text_input('上一次原版累计买力（可选）'); curr=st.text_input('本次原版累计买力（可选）')
        rules={'交易所实时买力':'−2至2温和；>4强劲；>8爆买；<−4抛售；<−8严重抛售（原文疑似笔误，暂按此解释）','交易所中线多空':'通常±100，极端±120；≤−100超跌观察，累计买力回升才可进一步确认','纽纳中线累计买力':'历史参考：2020年3000多，2022年−2000多，不是固定触发线','SPY短线动能':'≥80超买，<30超跌，<−10高度超跌','QQQ短线动能':'60–70严重超买，15–20严重超卖；区间外延伸仅研究','SPY中线动能':'通常±150；原文−121超卖；历史−250对应7级、−284对应9级（非触发公式）','QQQ/罗素中线动能':'历史波段峰值可超过±200；无明确买点阈值'}
        st.write(rules[kind])
        if val.strip():
            try:
                v=float(val); assert np.isfinite(v)
                if kind=='交易所实时买力': msg='爆买' if v>8 else '强劲' if v>4 else '严重抛售（推断）' if v<-8 else '抛售' if v<-4 else '温和' if abs(v)<=2 else '过渡区'
                elif kind=='交易所中线多空': msg='空方极值，观察反弹' if v<=-100 else '多方极端区' if v>=100 else '常见区间'
                elif kind=='SPY短线动能': msg='高度超跌' if v<-10 else '超跌' if v<30 else '超买' if v>=80 else '常见区间'
                elif kind=='QQQ短线动能': msg='严重超卖或更低（延伸研究）' if v<=20 else '严重超买或更高（延伸研究）' if v>=60 else '常见区间'
                else: msg='仅历史参考，不自动评级'
                st.info(msg)
            except (ValueError,AssertionError): st.warning('请输入有限数字')
        if prev.strip() and curr.strip():
            try: st.write('累计买力本次回升（单次变化不足以确认反转）' if float(curr)>float(prev) else '累计买力未回升')
            except ValueError: st.warning('累计买力请输入数字')
    st.caption('独立评级：过去5日短动能Z≤−1.5为1级观察；过去10日中动能Z≤−2为4级、≤−3为7级；20日压力连续两次上升加一级，再同时站上EMA20和前5日高点加一级。未回测，不是滕叔买点。')


def render_multi_levels(t,d,live,price,now):
    st.markdown('### 多周期关键点位')
    frames={'日线':d,'周线':weekly(d)}
    if st.checkbox('同时加载5 / 15 / 60分钟关键线',key='multi_'+t):
        for n in (5,15,60):
            try: frames[f'{n}分钟']=regular_complete(intraday((t,),'5d' if n<60 else '1mo',f'{n}m').get(t),now,n)
            except Exception: pass
    rows=[]
    for label,q in frames.items():
        if q is None or len(q)<30: continue
        s,r,_=local_zones(q,price,label)
        # Prior completed extremes are reference levels, not confirmed resistance.
        for side,zs in [('支撑',s),('压力',r)]:
            for i,z in enumerate(zs,1): rows.append({'周期':label,'类型':side+str(i),'下沿':z['low'],'上沿':z['high'],'依据':z['sources']})
        for n in (20,60):
            if len(q)>=n:
                for side,v in [('历史高点',q.High.tail(n).max()),('历史低点',q.Low.tail(n).min())]: rows.append({'周期':label,'类型':f'{n}根{side}','下沿':v,'上沿':v,'依据':'完整K线区间极值'})
    if rows: st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,use_container_width=True)
    st.caption('历史高低点为补充参考，并非必然有效支撑或阻力；不同周期独立计算。')
    x=research_series(d); state,tier=research_state(x); st.write(f'独立九级研究：{tier} · {state}'); st.write('5/10/20/60日压力代理：'+' / '.join(fmt(x.iloc[-1][f'pressure{n}'])+'%' for n in (5,10,20,60)))


def render_journal():
    st.subheader('交易成长 · 纪律与复盘')
    st.caption('本页记录仅在当前会话保存，请下载CSV备份，下次可导入。手动记录已平仓交易，不连接券商。')
    columns=['日期','标的','类型','级别','净盈亏','初始风险','纪律通过','纪律总数','备注']
    if 'journal650' not in st.session_state: st.session_state.journal650=pd.DataFrame(columns=columns)
    upload=st.file_uploader('导入历史日志CSV',type=['csv'])
    if upload and st.button('载入并替换当前日志'):
        try:
            df=pd.read_csv(upload); assert set(columns)<=set(df.columns); df=df[columns]; df['日期']=pd.to_datetime(df['日期'],errors='raise').dt.date.astype(str)
            for k in ['级别','净盈亏','初始风险','纪律通过','纪律总数']: df[k]=pd.to_numeric(df[k],errors='raise'); assert np.isfinite(df[k]).all()
            assert (df['初始风险']>0).all() and (df['纪律总数']>0).all() and (df['纪律通过']>=0).all() and (df['纪律通过']<=df['纪律总数']).all(); st.session_state.journal650=df
        except Exception: st.error('CSV格式或数值无效')
    with st.form('journal_form',clear_on_submit=True):
        dt=st.date_input('平仓日期'); t=st.text_input('标的'); typ=st.selectbox('交易类型',['短线','中线','长线','期权']); level=st.selectbox('手动买点级别（0=未知）',list(range(10))); pnl=st.number_input('已实现净盈亏（含费用，美元）',value=0.); r=st.number_input('初始计划风险（美元）',min_value=.01,value=50.); checks=[st.checkbox(k) for k in ['符合策略','完整K线确认','设置止损','仓位合规','没有追高','有时间监控或安排预警','已复盘']]; note=st.text_area('备注'); save=st.form_submit_button('记录交易')
    if save and t.strip(): st.session_state.journal650=pd.concat([st.session_state.journal650,pd.DataFrame([[str(dt),t.upper().strip(),typ,level,pnl,r,sum(checks),len(checks),note]],columns=columns)],ignore_index=True)
    df=st.session_state.journal650; st.dataframe(df,hide_index=True,use_container_width=True); st.download_button('下载日志CSV',df.to_csv(index=False).encode('utf-8-sig'),'trade_journal.csv','text/csv')
    if not df.empty:
        window=st.selectbox('复盘范围',['最近7天','最近30天','全部']); a=df.sort_values('日期',kind='stable'); dates=pd.to_datetime(a['日期']); today=pd.Timestamp.now(tz=CT).tz_localize(None).normalize(); a=a[(dates<=today)&(dates>=today-pd.Timedelta(days=6 if window=='最近7天' else 29))] if window!='全部' else a
        if not a.empty:
            p=a['净盈亏'].astype(float); eq=np.r_[0,p.cumsum()]; loss=-p[p<0].sum(); st.write(f'交易 {len(a)} 次 · 胜率 {(p>0).mean()*100:.1f}% · 净盈亏 ${p.sum():.2f} · 已平仓最大回撤 ${max(np.maximum.accumulate(eq)-eq):.2f}'); st.write(f'盈利因子 {fmt(p[p>0].sum()/loss) if loss>0 else "无亏损样本"} · 平均R {(p/a["初始风险"].astype(float)).mean():.2f} · 纪律执行率 {100*a["纪律通过"].sum()/a["纪律总数"].sum():.1f}%'); st.write('按级别复盘'); st.dataframe(a.groupby('级别')['净盈亏'].agg(['count','sum','mean']),use_container_width=True)
    st.markdown('### 阶段目标（原文参考，非收益预测）'); st.table(pd.DataFrame([['1个月',1,0,'—','30%+'],['3个月',2,1,'—','50%+'],['半年',3,2,'—','60%'],['一年',5,3,'识别长线机会','70%']],columns=['阶段','短线盈利次数','中线盈利次数','长线','期权胜率参考']))
    st.caption('原文短线收益目标3%/5%/累计10%/15%，中线10%/累计15%/20%，长线30%+；不作为盈利承诺。盈利次数不等于策略执行正确。')
    stop_pct=st.number_input('假设止损幅度 %',min_value=.1,max_value=100.,value=5.); avail=st.number_input('可用现金（美元）',min_value=0.,value=float(capital)); budget=capital*risk_pct/100; st.write(f'单笔风险预算 ${budget:,.2f} · 风险约束仓位上限 ${min(capital,avail,budget/(stop_pct/100)):,.2f}'); st.caption('原文仓位参考：短线2%，中线20–50%，长线60–90%；本程序不自动采用这些高仓位比例，杠杆ETF有每日重置与跳空风险。')


dashboard()
