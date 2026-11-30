import math
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from engine import evaluate, indicators, position, DEFAULT_WEIGHTS

st.set_page_config(page_title='VCP Scanner 2.0', layout='wide', page_icon='📈')
st.markdown('''<style>.block-container{max-width:1080px;padding-top:2rem;padding-bottom:2rem} [data-testid="stMetricValue"]{font-size:1.55rem} [data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px} @media(max-width:640px){.block-container{padding-left:1rem;padding-right:1rem} [data-testid="stMetricValue"]{font-size:1.2rem}}</style>''',unsafe_allow_html=True)
st.title('VCP Scanner 2.0')
st.caption('日线选股 · 盘中监控 · Yahoo Finance 非保证实时行情')
POOLS={'大盘':'QQQ SPY IWM','科技巨头':'NVDA MSFT GOOGL AMZN META AAPL TSLA','半导体':'AVGO AMD TSM MU INTC MRVL','光通信':'AXTI AAOI COHR CRDO GLW','AI 云计算':'NBIS CRWV ORCL','存储':'SNDK STX WDC','医药':'XLV LLY NVO SMMT','防御':'KO WMT COST'}
NY='America/New_York'
with st.sidebar:
    st.header('扫描设置')
    groups=st.multiselect('板块',list(POOLS),default=['大盘','科技巨头','半导体','AI 云计算','光通信'])
    custom=st.text_input('添加股票代码（空格或逗号）')
    benchmark=st.selectbox('相对强度基准',['QQQ','SPY'])
    interval=st.selectbox('刷新间隔（秒）',[0,60,180,300,900],index=1)
    weights={k:st.slider(k,0,100,v,5) for k,v in DEFAULT_WEIGHTS.items()}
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
symbols=list(dict.fromkeys(' '.join(POOLS[g] for g in groups).split()+custom.upper().replace(',',' ').split()))[:50]
if not symbols or not sum(weights.values()): st.warning('请选择股票并设置非零权重。'); st.stop()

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
    now=pd.Timestamp.now(tz=NY); tickers=tuple(dict.fromkeys(symbols+[benchmark,'QQQ','SPY']))
    try: data=daily(tickers)
    except Exception as e: st.error(f'日线读取失败：{e}'); return
    try: live=intraday(tickers)
    except Exception as e: live={}; st.warning(f'盘中数据读取失败：{e}')
    if not all(t in data for t in [benchmark,'QQQ','SPY']): st.error('基准日线缺失，暂停分析'); return
    market_ok=all(indicators(data[t]).Close.iloc[-1]>indicators(data[t]).SMA50.iloc[-1] for t in ['QQQ','SPY'])
    st.caption(f'扫描时间 {now:%m/%d %H:%M:%S} ET · 完整日线 {data[benchmark].index[-1]:%Y-%m-%d} · 大盘过滤 {"通过" if market_ok else "未通过"}')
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
            results[t]=dict(r=r,close=close,price=price,stamp=stamp,change=change,rv=rv,status=status,entry=entry,checks=checks,risk=risk,dist=dist,fresh=fresh)
        except Exception as e: failures.append(f'{t}: {e}')
    if failures: st.caption('未分析：'+'；'.join(failures))
    if not results: st.error('暂无可分析标的'); return
    a,b,c=st.columns(3); a.metric('已扫描',len(results)); b.metric('待突破',sum(x['status']=='接近突破' for x in results.values())); c.metric('突破候选',sum(x['status']=='盘中突破候选' for x in results.values()))
    st.caption('价格为最近可取得的5分钟K线收盘价，不是逐笔报价；时间为K线起始时间。交易所覆盖及延迟不保证。')
    tab1,tab2=st.tabs(['📋 股票看板','📈 个股详情'])
    with tab1:
        sort=st.selectbox('排序',['综合','趋势','VCP','盘中入场','涨跌幅']); filt=st.multiselect('过滤状态',list(dict.fromkeys(x['status'] for x in results.values())))
        def key(t):
            x=results[t]; v={'综合':x['r']['total'],'趋势':x['r']['trend'],'VCP':x['r']['shape'],'盘中入场':x['entry'],'涨跌幅':x['change']}[sort]; return v if pd.notna(v) else -1e9
        for t in sorted(results,key=key,reverse=True):
            x=results[t]; r=x['r']
            if filt and x['status'] not in filt: continue
            with st.container(border=True):
                a,b=st.columns([1,1]); a.markdown(f'### {t}'); a.caption(x['status']); b.metric('最近5分K线价',fmt(x['price']),f'{x["change"]:+.2f}%' if pd.notna(x['change']) else None)
                st.caption(f'行情时间：{x["stamp"]:%m/%d %H:%M} ET' if x['stamp'] is not None else '暂无盘中行情')
                scores(r); st.progress(x['entry']/100,text=f'盘中条件满足度 {x["entry"]:.0f}/100（非胜率）')
                st.caption(f'Pivot ${fmt(r["pivot"])} · 止损 ${fmt(r["stop"])} · 同时段量比 {fmt(x["rv"])}')
        rows=[{'代码':t,'状态':x['status'],'价格':x['price'],'时间':str(x['stamp']),'综合':x['r']['total'],'趋势':x['r']['trend'],'VCP':x['r']['shape'],'入场':x['entry'],'Pivot':x['r']['pivot'],'止损':x['r']['stop']} for t,x in results.items()]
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
        for k,v in r['scores'].items(): st.progress(v/100,text=f'{k} {v:.0f} · 权重 {weights[k]/sum(weights.values()):.0%}')
        entry=x['price']; stop=r['stop']; R=entry-stop
        st.write(f'参考价 ${fmt(entry)} · 止损 ${fmt(stop)} · 风险 {fmt(x["risk"])}%')
        if np.isfinite(R) and R>0 and stop>0:
            st.write(f'2R ${fmt(entry+2*R)} · 3R ${fmt(entry+3*R)}'); st.write(f'参考股数：{position(entry,stop,capital,risk_pct) if x["status"]=="盘中突破候选" else 0}')
        st.caption('仅为研究参数，未回测验证。日线仍排除纽约当天；行情缺失时不填假数据。自动刷新仅在网页会话活跃时运行。')

dashboard()
