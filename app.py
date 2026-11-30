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
from engine import evaluate, indicators, position, DEFAULT_WEIGHTS

st.set_page_config(page_title='VCP Pro 3.0', layout='wide', page_icon='📈')
st.markdown("""<style>
.block-container{max-width:980px;padding:2.8rem .85rem 2rem} .vcard{border:1px solid #dce2e8;border-radius:14px;padding:13px;margin:0 0 4px;background:var(--secondary-background-color);color:var(--text-color)} .vhead{display:flex;align-items:center;justify-content:space-between;gap:8px}.vname{font-size:17px;font-weight:750}.vmuted{font-size:12px;opacity:.72}.vprice{font-size:23px;font-weight:750;text-align:right;font-variant-numeric:tabular-nums}.vgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:10px 0}.vtrack{height:5px;background:#9299a333;border-radius:5px;overflow:hidden}.vtrack i{display:block;height:100%;border-radius:5px}.vfoot{display:flex;justify-content:space-between;gap:5px;font-size:12px;flex-wrap:wrap}.vsummary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin:8px 0}.vsummary>div{border:1px solid #dce2e8;border-radius:10px;padding:8px;text-align:center}.vsummary b{display:block;font-size:21px}.vcard svg{width:75px;height:35px;flex-shrink:0} @media(max-width:640px){.vprice{font-size:19px}.vname{font-size:15px}.vcard{padding:10px}.vgrid{gap:5px}.vcard svg{width:55px}}
</style>""",unsafe_allow_html=True)
st.markdown('## VCP Pro 3.0')
st.caption('日线选股 · 盘中监控 · Yahoo Finance 非保证实时行情')
POOLS={'大盘':'QQQ SPY IWM','科技巨头':'NVDA MSFT GOOGL AMZN META AAPL TSLA','半导体':'AVGO AMD TSM MU INTC MRVL','光通信':'AXTI AAOI COHR CRDO GLW','AI 云计算':'NBIS CRWV ORCL','存储':'SNDK STX WDC','医药':'XLV LLY NVO SMMT','防御':'KO WMT COST'}
NY='America/New_York'
CT='America/Chicago'
NAMES=dict(zip('QQQ SPY IWM NVDA MSFT GOOGL AMZN META AAPL TSLA AVGO AMD TSM MU INTC MRVL AXTI AAOI COHR CRDO GLW NBIS CRWV ORCL SNDK STX WDC XLV LLY NVO SMMT KO WMT COST'.split(),'纳指ETF 标普ETF 罗素ETF 英伟达 微软 谷歌 亚马逊 Meta 苹果 特斯拉 博通 超威 台积电 美光 英特尔 迈威尔 AXT 应用光电 相干 Credo 康宁 Nebius CoreWeave 甲骨文 闪迪 希捷 西部数据 医疗ETF 礼来 诺和诺德 Summit 可口可乐 沃尔玛 好市多'.split()))
EXTRA={'趋势':15,'相对强度':15,'VCP结构':15,'成交量':12,'ATR':8,'布林带':8,'价格结构':7,'突破量比':5,'VWAP':5,'MACD':4,'RSI':3,'板块强弱':3}
SECTOR_ETF={'科技巨头':'XLK','半导体':'SOXX','光通信':'XLK','AI 云计算':'XLK','存储':'SOXX','医药':'XLV','防御':'XLP','大盘':'SPY'}
def sector_of(t): return next((g for g,v in POOLS.items() if t in v.split()),'自选')
def stamp_ct(t): return t.tz_convert(CT).strftime('%m/%d %H:%M CT') if t is not None else '无行情'
def spark(s, col):
    if s is None or len(s)<2: return ''
    v=s.Close.tail(48).to_numpy(dtype=float); lo,hi=v.min(),v.max(); y=32-29*(v-lo)/max(hi-lo,1e-9)
    pts=' '.join(f'{i*96/(len(v)-1):.1f},{a:.1f}' for i,a in enumerate(y))
    return f'<svg viewBox="0 0 96 36" aria-label="真实盘中走势图"><polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/></svg>'

with st.sidebar:
    st.header('扫描设置')
    groups=st.multiselect('板块',list(POOLS),default=['大盘','科技巨头','半导体','AI 云计算','光通信'])
    custom=st.text_input('添加股票代码（空格或逗号）')
    benchmark=st.selectbox('相对强度基准',['QQQ','SPY'])
    interval=st.selectbox('刷新间隔（秒）',[0,60,180,300,900],index=1)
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
    if st.button('立即刷新'): st.cache_data.clear(); st.rerun()
fav=[t for t in favorites.upper().replace(',',' ').split() if re.fullmatch(r'[A-Z0-9.^=-]{1,12}',t)]
symbols=[t for t in dict.fromkeys(' '.join(POOLS[g] for g in groups).split()+custom.upper().replace(',',' ').split()+fav) if re.fullmatch(r'[A-Z0-9.^=-]{1,12}',t)][:50]
if not symbols or not sum(extra_weights.values()): st.warning('请选择股票并设置非零权重。'); st.stop()

@st.cache_data(ttl=300,show_spinner=False)
def daily(tickers):
    import yfinance as yf
    raw=yf.download(list(tickers),period='2y',interval='1d',auto_adjust=True,group_by='ticker',threads=True,progress=False,timeout=15)
    out={}; today=pd.Timestamp.now(tz=NY).date()
    for t in tickers:
        try:
            d=raw[t].copy() if isinstance(raw.columns,pd.MultiIndex) else raw.copy()
            d.index=pd.DatetimeIndex(d.index).tz_localize(None).normalize()
            d=d[d.index.date<today].dropna(subset=['Open','High','Low','Close','Volume']).sort_index()
            if len(d)>=252: out[t]=d
        except (KeyError,ValueError,TypeError): continue
    return out

@st.cache_data(ttl=50,show_spinner=False)
def intraday(tickers,period='5d',interval='5m'):
    import yfinance as yf
    raw=yf.download(list(tickers),period=period,interval=interval,auto_adjust=True,group_by='ticker',threads=True,progress=False,timeout=15,prepost=False)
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
    return out

def session_bars(d):
    if d is None or d.empty: return None
    return d[d.index.date==d.index[-1].date()]

def aggregate(d):
    s=session_bars(d)
    if s is None or s.empty: return None
    return pd.DataFrame({'Open':[s.Open.iloc[0]],'High':[s.High.max()],'Low':[s.Low.min()],'Close':[s.Close.iloc[-1]],'Volume':[s.Volume.sum()]},index=[pd.Timestamp(s.index[-1].date())])

def current_setup(d,b,now,market_ok):
    # Evaluate with a zero-volume placeholder after the last complete day so the engine's pre-signal setup uses all complete days.
    date=pd.Timestamp(now.date()); date=max(date,d.index[-1]+pd.Timedelta(days=1),b.index[-1]+pd.Timedelta(days=1))
    def extend(x):
        c=x.Close.iloc[-1]; return pd.concat([x,pd.DataFrame({'Open':[c],'High':[c],'Low':[c],'Close':[c],'Volume':[0.]},index=[date])])
    return evaluate(extend(d),extend(b),weights,min_rvol,max_depth,max_stop,max_ext,buffer,market_ok,require_market,min_shape)

def same_time_rvol(d):
    s=session_bars(d)
    if s is None: return np.nan
    # Ignore the newest potentially unfinished bar, compare matching completed 5-minute slots across prior sessions.
    now=pd.Timestamp.now(tz=NY); s=s[s.index+pd.Timedelta(minutes=5)<=now]
    if s.empty: return np.nan
    cut=s.index[-1].time(); hist=d[d.index.date<s.index[-1].date()]
    hist=hist[hist.index.time<=cut]; totals=hist.groupby(hist.index.date).Volume.sum(); counts=hist.groupby(hist.index.date).Volume.count(); totals=totals[counts==len(s)]
    if len(totals)<2 or totals.mean()<=0: return np.nan
    return float(s.Volume.sum()/totals.mean())

def fmt(x): return f'{x:.2f}' if pd.notna(x) and np.isfinite(x) else '—'

def color(v): return '#16856a' if v>=80 else '#a77a18' if v>=60 else '#c24555'

def scores(r):
    for label,key in [('趋势','trend'),('VCP','shape'),('综合','total')]:
        v=r[key]; st.markdown(f'<div style="display:flex;justify-content:space-between;font-size:13px">{label}<b style="color:{color(v)}">{v:.0f}</b></div><div style="height:6px;background:#a0a0a033;border-radius:6px;margin-bottom:9px"><div style="height:6px;width:{max(0,min(100,v))}%;background:{color(v)};border-radius:6px"></div></div>',unsafe_allow_html=True)

@st.fragment(run_every=interval or None)
def dashboard():
    now=pd.Timestamp.now(tz=NY); tickers=tuple(dict.fromkeys(symbols+[benchmark,'QQQ','SPY','^VIX','SOXX','XLK','XLV','XLP']))
    try: data=daily(tickers)
    except Exception as e: st.error(f'日线读取失败：{e}'); return
    try: live=intraday(tickers)
    except Exception as e: live={}; st.warning(f'盘中数据读取失败：{e}')
    if not all(t in data for t in [benchmark,'QQQ','SPY']): st.error('基准日线缺失，暂停分析'); return
    market_ok=all(indicators(data[t]).Close.iloc[-1]>indicators(data[t]).SMA50.iloc[-1] for t in ['QQQ','SPY'])
    st.caption(f'扫描时间 {now.tz_convert(CT):%m/%d %H:%M:%S} CT · 完整日线 {data[benchmark].index[-1]:%Y-%m-%d} · 大盘过滤 {"通过" if market_ok else "未通过"}')
    results={}; failures=[]
    for t in symbols:
        try:
            d=data[t]; b=data[benchmark]
            if d.index[-1]!=b.index[-1] or (now.date()-d.index[-1].date()).days>4: raise ValueError('日线不同步或过期')
            close=evaluate(d,b,weights,min_rvol,max_depth,max_stop,max_ext,buffer,market_ok,require_market,min_shape)
            r=current_setup(d,b,now,market_ok); q=live.get(t); s=session_bars(q)
            price=float(s.Close.iloc[-1]) if s is not None else np.nan; stamp=s.index[-1] if s is not None else None
            age=(now-stamp).total_seconds()/60 if stamp is not None else np.inf
            fresh=bool(stamp is not None and stamp.date()==now.date() and 0<=age<=20 and now.weekday()<5 and (9*60+30)<=now.hour*60+now.minute<16*60)
            change=100*(price/d.Close.iloc[-1]-1) if stamp is not None and stamp.date()>d.index[-1].date() else np.nan
            rv=same_time_rvol(q) if q is not None else np.nan; pivot=r['pivot']; stop=r['stop']; dist=100*(price/pivot-1) if pivot>0 else np.nan; risk=100*(price-stop)/price if price>0 else np.nan
            checks={'日线形态合格':r['setup'],'最新盘中数据':fresh,'价格突破枢轴':bool(0<dist<=max_ext),'同时段量比达标':bool(rv>=min_rvol),'风险距离合格':bool(stop>0 and 0<risk<=max_stop),'大盘过滤':market_ok or not require_market}
            entry=100*sum(checks.values())/len(checks)
            if not fresh: status='行情非当前'
            elif pd.notna(r['support']) and s.Low.min()<r['support']: status='支撑失效'
            elif all(checks.values()): status='盘中突破候选'
            elif r['setup'] and -3<=dist<=0: status='接近突破'
            elif r['setup'] and dist>0: status='突破待确认'
            elif r['setup']: status='形态观察'
            else: status='未达条件'
            z=indicators(d).iloc[-1]
            vwap=float(((s.High+s.Low+s.Close)/3*s.Volume).sum()/s.Volume.sum()) if s is not None and s.Volume.sum()>0 else np.nan
            etf=data.get(SECTOR_ETF.get(sector_of(t),benchmark)); sector_rs=np.nan
            if etf is not None:
                aligned=pd.concat([d.Close,etf.Close],axis=1,join='inner').dropna()
                if len(aligned)>20: sector_rs=100*((aligned.iloc[-1,0]/aligned.iloc[-21,0])/(aligned.iloc[-1,1]/aligned.iloc[-21,1])-1)
            bounded=lambda a: float(np.clip(a,0,100)) if np.isfinite(a) else np.nan
            factors={'趋势':r['trend'],'相对强度':r['rs'],'VCP结构':bounded(35*len(r['pairs'])),'成交量':r['scores']['成交量'],'ATR':bounded(100*(1.5-r['atr_ratio'])),'布林带':bounded(100*(1.5-r['bbw_ratio'])),'价格结构':r['scores']['价格结构'],'突破量比':bounded(50*rv/min_rvol),'VWAP':bounded(50+500*(price/vwap-1)) if vwap>0 else np.nan,'MACD':bounded(50+1000*z.MACDhist/z.Close),'RSI':bounded(z.RSI),'板块强弱':bounded(50+3*sector_rs)}
            den=sum(extra_weights[k] for k,v in factors.items() if np.isfinite(v)); composite=sum(extra_weights[k]*v for k,v in factors.items() if np.isfinite(v))/den if den else np.nan
            results[t]=dict(factors=factors,composite=composite,coverage=den/sum(extra_weights.values()),vwap=vwap,r=r,close=close,price=price,stamp=stamp,change=change,rv=rv,status=status,entry=entry,checks=checks,risk=risk,dist=dist,fresh=fresh)
        except Exception as e: failures.append(f'{t}: {e}')
    if failures: st.caption('未分析：'+'；'.join(failures))
    if not results: st.error('暂无可分析标的'); return
    def stat(label,value): return f'<div><span class="vmuted">{label}</span><b>{value}</b></div>'
    market_cards=[]
    for t in ['QQQ','SPY','^VIX']:
        q=session_bars(live.get(t)); market_cards.append(stat(t,fmt(float(q.Close.iloc[-1])) if q is not None else '—'))
    st.markdown('<div class="vsummary">'+''.join(market_cards)+'</div>',unsafe_allow_html=True)
    st.markdown('<div class="vsummary">'+stat('扫描',len(results))+stat('接近突破',sum(x['status']=='接近突破' for x in results.values()))+stat('突破候选',sum(x['status']=='盘中突破候选' for x in results.values()))+'</div>',unsafe_allow_html=True)
    st.caption('最近5分钟K线价（可能未完成），非逐笔实时；日线仅使用已完成交易日，评分不是胜率。')
    tab1,tab2=st.tabs(['股票看板','个股详情'])
    with tab1:
        counts=[sum(lo<=x['r']['trend']<hi for x in results.values()) for lo,hi in [(80,101),(65,80),(45,65),(25,45),(0,25)]]
        st.caption('趋势模板分布（非做空信号）：'+' · '.join(f'{k} {v}' for k,v in zip(['强多','偏多','中性','偏弱','弱势'],counts)))
        group=st.radio('板块',['全部','自选']+list(POOLS),horizontal=True,label_visibility='collapsed')
        sort=st.selectbox('排序',['综合','趋势','VCP','盘中入场','涨跌幅']); filt=st.multiselect('过滤状态',list(dict.fromkeys(x['status'] for x in results.values())))
        def key(t):
            x=results[t]; v={'综合':x['composite'],'趋势':x['r']['trend'],'VCP':x['r']['shape'],'盘中入场':x['entry'],'涨跌幅':x['change']}[sort]; return v if pd.notna(v) else -1e9
        for t in sorted(results,key=key,reverse=True):
            x=results[t]; r=x['r']
            if filt and x['status'] not in filt: continue
            if group!='全部' and (t not in fav if group=='自选' else sector_of(t)!=group): continue
            col='#16856a' if x['change']>=0 else '#c24555'; ch=f'{x["change"]:+.2f}%' if pd.notna(x['change']) else '—'
            bars=''
            for label,v in [('趋势',r['trend']),('VCP',r['shape']),('综合',x['composite']),('入场',x['entry'])]:
                c=color(v) if np.isfinite(v) else '#999'; width=max(0,min(100,v)) if np.isfinite(v) else 0
                bars+=f'<div><span class="vmuted">{label}</span> <b style="color:{c};font-size:13px">{fmt(v) if not np.isfinite(v) else round(v)}</b><div class="vtrack"><i style="width:{width}%;background:{c}"></i></div></div>'
            q=session_bars(live.get(t)); name=html.escape(NAMES.get(t,'')); sym=html.escape(t)
            st.markdown(f'<div class="vcard"><div class="vhead"><div><div class="vname">{sym} {name}</div><div class="vmuted">{x["status"]}</div></div>{spark(q,col)}<div><div class="vprice">{fmt(x["price"])}</div><div style="text-align:right;color:{col};font-size:13px">{ch}</div></div></div><div class="vgrid">{bars}</div><div class="vfoot"><span>Pivot {fmt(r["pivot"])}</span><span>止损 {fmt(r["stop"])}</span><span>量比 {fmt(x["rv"])}</span></div><div class="vmuted">{stamp_ct(x["stamp"])} · 评分覆盖 {x["coverage"]:.0%}</div></div>',unsafe_allow_html=True)
            with st.expander(f'{t} 展开分析'):
                st.write(' · '.join(('✓ ' if v else '✗ ')+k for k,v in x['checks'].items()))
                st.write('收缩幅度：'+(' / '.join(f'{p["depth"]:.1f}%' for p in r['pairs']) or '未识别'))
                st.write(f'ATR相对值 {fmt(r["atr_ratio"])} · 布林带相对值 {fmt(r["bbw_ratio"])} · VWAP {fmt(x["vwap"])}')
                st.dataframe(pd.DataFrame({'因子':list(x['factors']),'分数':list(x['factors'].values()),'权重':list(extra_weights.values())}).round(1),hide_index=True)
        rows=[{'代码':t,'状态':x['status'],'价格':x['price'],'时间':str(x['stamp']),'综合':x['composite'],'趋势':x['r']['trend'],'VCP':x['r']['shape'],'入场':x['entry'],'Pivot':x['r']['pivot'],'止损':x['r']['stop']} for t,x in results.items()]
        st.download_button('导出 CSV',pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig'),'vcp_scan.csv')
    with tab2:
        t=st.selectbox('股票',list(results)); x=results[t]; r=x['r']; st.subheader(f'{t} · {x["status"]}')
        period=st.radio('K线周期',['日线','1分钟','5分钟','15分钟','30分钟','60分钟'],horizontal=True)
        if period=='日线': q=indicators(data[t]).tail(160)
        else:
            mapping={'1分钟':('5d','1m'),'5分钟':('5d','5m'),'15分钟':('5d','15m'),'30分钟':('5d','30m'),'60分钟':('1mo','60m')}; p,i=mapping[period]
            try: q=indicators(intraday((t,),p,i)[t]).tail(180)
            except Exception: q=None; st.warning('该周期暂时无数据')
        if q is not None and not q.empty:
            fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.75,.25],vertical_spacing=.04)
            fig.add_trace(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,name=period),row=1,col=1)
            for k in ['SMA20','SMA50','BBupper','BBlower']: fig.add_trace(go.Scatter(x=q.index,y=q[k],name=k,line=dict(width=1)),row=1,col=1)
            for k in ['pivot','stop']:
                if np.isfinite(r[k]): fig.add_hline(y=r[k],line_dash='dash',annotation_text=k,row=1,col=1)
            fig.add_trace(go.Bar(x=q.index,y=q.Volume,name='成交量'),row=2,col=1)
            fig.update_layout(height=460,margin=dict(l=5,r=5,t=10,b=5),xaxis_rangeslider_visible=False,legend=dict(orientation='h',y=-.15)); st.plotly_chart(fig,use_container_width=True)
            z=q.iloc[-1]; st.dataframe(pd.DataFrame({'指标':['ATR14','ATR%','布林带宽%','RSI14','MACD柱','RVOL（同周期）'],'数值':[z.ATR,z['ATR%'],z.BBW,z.RSI,z.MACDhist,z.RVOL]}).round(3),hide_index=True)
        st.markdown('**盘中入场检查**');
        for k,v in x['checks'].items(): st.write(('✅ ' if v else '— ')+k)
        st.caption('盘中候选不是日线确认；日线确认：'+x['close']['status']+'（'+str(x['close']['date'].date())+'）')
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
        st.caption('仅为研究参数，未回测验证。日线仍排除纽约当天；行情缺失时不填假数据。自动刷新仅在网页会话活跃时运行。')

dashboard()
