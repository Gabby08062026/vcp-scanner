import math
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from engine import evaluate, indicators, position, DEFAULT_WEIGHTS

st.set_page_config(page_title='VCP Scanner',layout='wide')
st.title('VCP Scanner · 美股波段研究')
st.caption('日线 · 多头 VCP 候选识别 · 非交易指令；评分不是胜率。')
POOLS={'大盘':'QQQ SPY IWM','科技巨头':'NVDA MSFT GOOGL AMZN META AAPL TSLA','半导体':'AVGO AMD TSM MU INTC MRVL','光通信':'AXTI AAOI COHR CRDO GLW','AI 云计算':'NBIS CRWV ORCL','存储':'SNDK STX WDC','医药':'XLV LLY NVO SMMT','防御':'KO WMT COST'}
with st.sidebar:
    st.header('配置')
    demo=st.toggle('演示数据（无需网络）',value=False)
    groups=st.multiselect('股票板块',list(POOLS),default=['大盘','科技巨头','半导体','AI 云计算','光通信'])
    custom=st.text_input('额外自选代码（空格或逗号）','')
    benchmark=st.selectbox('相对强度基准',['QQQ','SPY'])
    interval=st.selectbox('自动刷新间隔（秒）',[0,60,300,900,1800],index=2)
    st.subheader('综合评分权重（自动归一化）')
    weights={k:st.slider(k,0,100,v,5) for k,v in DEFAULT_WEIGHTS.items()}
    st.subheader('入场过滤')
    min_rvol=st.number_input('突破 RVOL 下限',1.,5.,1.5,.1)
    max_depth=st.number_input('末次收缩最大幅度 %',2.,20.,8.,.5)
    max_stop=st.number_input('最大止损距离 %',1.,15.,8.,.5)
    max_ext=st.number_input('突破最大追高 %',.5,10.,3.,.5)
    min_shape=st.slider('形态最低评分',0,100,65)
    buffer=st.number_input('支撑下方 ATR 缓冲倍数',0.,2.,.25,.05)
    require_market=st.toggle('要求 QQQ 与 SPY 均在 SMA50 上方',True)
    capital=st.number_input('研究账户金额 USD（手动输入）',min_value=0.,value=10000.,step=500.)
    risk_pct=st.number_input('单笔账户风险 %',.1,2.,.5,.1)
    if st.button('立即刷新行情'): st.cache_data.clear(); st.rerun()

symbols=list(dict.fromkeys(' '.join(POOLS[g] for g in groups).split()+custom.upper().replace(',',' ').split()))
symbols=symbols[:50]
if not symbols: st.warning('请选择股票。'); st.stop()
if not sum(weights.values()): st.warning('至少一个权重大于零。'); st.stop()

@st.cache_data(ttl=45,show_spinner=False)
def fetch(tickers,demo):
    if demo:
        end=pd.Timestamp.now(tz='America/New_York').normalize().tz_localize(None)-pd.Timedelta(days=1)
        dates=pd.bdate_range(end=end,periods=340); out={}
        for j,t in enumerate(tickers):
            rng=np.random.default_rng(100+j); c=90*np.exp(np.cumsum(rng.normal(.001,.012,len(dates)))); o=c*(1+rng.normal(0,.004,len(c))); spread=rng.uniform(.002,.012,len(c)); v=rng.integers(400000,1500000,len(c))
            out[t]=pd.DataFrame({'Open':o,'High':np.maximum(o,c)*(1+spread),'Low':np.minimum(o,c)*(1-spread),'Close':c,'Volume':v},index=dates)
        return out,[]
    import yfinance as yf
    # Conservative policy: exclude today's NY calendar date even after close.
    today=pd.Timestamp.now(tz='America/New_York').date(); raw=yf.download(list(tickers),period='2y',interval='1d',auto_adjust=True,group_by='ticker',threads=True,progress=False,timeout=15)
    out={}; errors=[]
    for t in tickers:
        try:
            d=raw[t].copy() if isinstance(raw.columns,pd.MultiIndex) else raw.copy(); d.index=pd.DatetimeIndex(d.index).tz_localize(None).normalize(); d=d[d.index.date<today].dropna(subset=['Open','High','Low','Close','Volume']);
            if len(d)<252: raise ValueError('历史数据不足')
            out[t]=d
        except Exception as e: errors.append(f'{t}: {e}')
    return out,errors

@st.fragment(run_every=interval if interval else None)
def dashboard():
    if demo: st.warning('演示模式：所有价格和日期序列均为合成数据，不可用于实际交易。')
    try: data,errors=fetch(tuple(dict.fromkeys(symbols+[benchmark,'QQQ','SPY'])),demo)
    except Exception as e: st.error(f'行情读取失败：{e}。可切换演示模式。'); return
    if not all(t in data for t in [benchmark,'QQQ','SPY']): st.error('基准数据缺失，停止生成信号。'); return
    market=[]
    for t in ['QQQ','SPY']:
        d=indicators(data[t]); market.append(bool(d.Close.iloc[-1]>d.SMA50.iloc[-1] and d.index[-1]==data[benchmark].index[-1]))
    market_ok=all(market)
    st.write(f'最近读取：{datetime.now(ZoneInfo("America/Chicago")):%Y-%m-%d %H:%M:%S} CT | 基准数据日：{data[benchmark].index[-1]:%Y-%m-%d} | 大盘过滤：{"通过" if market_ok else "不通过"}')
    age=(pd.Timestamp.now(tz='America/New_York').date()-data[benchmark].index[-1].date()).days
    if age>4 and not demo: st.error('基准行情可能过期（超过4个自然日）；暂停生成信号。'); return
    results={}
    for t in symbols:
        if t not in data: continue
        try: results[t]=evaluate(data[t],data[benchmark],weights,min_rvol,max_depth,max_stop,max_ext,buffer,market_ok,require_market,min_shape)
        except Exception as e: errors.append(f'{t}: {e}')
    if errors: st.warning('部分数据未能分析：'+'；'.join(errors))
    if not results: st.error('无可分析股票'); return
    rows=[]
    for t,r in results.items(): rows.append({'代码':t,'状态':r['status'],'数据日':str(r['date'].date()),'现价':r['price'],'涨跌%':r['change'],'综合':r['total'],'趋势':r['trend'],'RS':r['rs'],'形态':r['shape'],'入场':r['entry'],'Pivot':r['pivot'],'止损参考':r['stop'],'风险%':r['risk'],'RVOL':r['data'].RVOL.iloc[-1]})
    frame=pd.DataFrame(rows).set_index('代码'); a,b,c=st.columns(3); a.metric('已分析',len(frame)); b.metric('突破确认',int((frame['状态']=='突破确认').sum())); c.metric('接近 Pivot',int((frame['状态']=='接近Pivot').sum()))
    sort=st.selectbox('排序',['综合','趋势','形态','入场','RS','涨跌%'],key='sort'); statuses=st.multiselect('过滤状态',list(frame['状态'].unique()),key='statuses')
    view=frame[frame['状态'].isin(statuses)] if statuses else frame
    st.dataframe(view.sort_values(sort,ascending=False).round(2),use_container_width=True)
    st.download_button('导出本次扫描 CSV',frame.to_csv().encode('utf-8-sig'),'vcp_scan.csv','text/csv')
    ticker=st.selectbox('展开股票详情',list(frame.sort_values(sort,ascending=False).index),key='detail'); r=results[ticker]; d=r['data']; x=d.iloc[-1]
    st.subheader(f'{ticker} · {r["status"]}')
    a,b,c,e=st.columns(4); a.metric('综合',f'{r["total"]:.1f}'); b.metric('趋势',f'{r["trend"]:.1f}'); c.metric('形态',f'{r["shape"]:.1f}'); e.metric('入场条件满足度',f'{r["entry"]:.1f}')
    for k,v in r['scores'].items(): st.progress(float(v)/100,text=f'{k} {v:.1f}/100 · 权重 {weights[k]/sum(weights.values()):.1%}')
    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[.65,.18,.17],vertical_spacing=.04)
    q=d.tail(160); fig.add_trace(go.Candlestick(x=q.index,open=q.Open,high=q.High,low=q.Low,close=q.Close,name='日线'),row=1,col=1)
    for k in ['SMA50','SMA150','SMA200','BBupper','BBlower']:
        fig.add_trace(go.Scatter(x=q.index,y=q[k],name=k,line=dict(width=1)),row=1,col=1)
    for k,col in [('pivot','orange'),('stop','red')]:
        if math.isfinite(r[k]): fig.add_hline(y=r[k],line_dash='dash',line_color=col,annotation_text=k,row=1,col=1)
    for n,pair in enumerate(r['pairs'],1): fig.add_trace(go.Scatter(x=[pair['high_date'],pair['low_date']],y=[pair['high'],pair['low']],mode='lines+markers',name=f'T{n} {pair["depth"]:.1f}%'),row=1,col=1)
    fig.add_trace(go.Bar(x=q.index,y=q.Volume,name='成交量'),row=2,col=1); fig.add_trace(go.Scatter(x=q.index,y=q.VMA50,name='50日均量'),row=2,col=1)
    for k in ['ATR%','BBW']: fig.add_trace(go.Scatter(x=q.index,y=q[k],name=k),row=3,col=1)
    fig.update_layout(height=720,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.markdown('**入场硬条件**')
        for k,v in r['entry_checks'].items(): st.write(('✓ ' if v else '✗ ')+k)
        st.write('趋势模板 7 项通过：',sum(r['checks'])); st.write('相对基准收益差（比值法 %）：', {k:round(v,2) for k,v in r['rel'].items()})
        st.write('收缩记录：',pd.DataFrame(r['pairs']).round(2) if r['pairs'] else '未识别')
    with right:
        st.markdown('**指标与风险**')
        st.dataframe(pd.DataFrame({'指标':['ATR14','ATR%','布林带宽%','RSI14','MACD柱','RVOL','5/50日均量比','ATR%比60日中位数','带宽比60日中位数','Pivot','参考止损','3R参考目标'], '数值':[x.ATR,x['ATR%'],x.BBW,x.RSI,x.MACDhist,x.RVOL,r['dry'],r['atr_ratio'],r['bbw_ratio'],r['pivot'],r['stop'],r['target']]}).round(3),hide_index=True)
        shares=position(r['price'],r['stop'],capital,risk_pct) if r['status']=='突破确认' else 0
        st.write(f'信号合格时按收盘参考价估算股数：{shares}（非实际订单）')
    st.markdown('**出场检查（已有仓位）**：以实际成交价和入场时锁定的止损为准；不使用每日重算的止损替代原止损。')
    held=st.checkbox('检查已有仓位',key=f'held_{ticker}')
    if held:
        e1,e2=st.columns(2); actual=e1.number_input('实际入场价',min_value=.01,value=float(round(r['price'],2)),key=f'ent_{ticker}'); fixed=e2.number_input('入场时锁定止损',min_value=.01,value=float(round(r['price']*.95,2)),key=f'stop_{ticker}')
        if fixed>=actual: st.warning('初始止损应低于入场价。')
        else:
            R=actual-fixed; st.write(f'当前浮动 R：{(r["price"]-actual)/R:.2f}；2R：${actual+2*R:.2f}；3R：${actual+3*R:.2f}')
            if x.Low<=fixed: st.error('最新完整日线低点触及初始止损；无法判断实际成交价。')
            elif x.Close<x.SMA50: st.warning('收盘跌破 SMA50：趋势退出观察。')
            elif x.High>=actual+3*R: st.success('当日曾达到3R参考目标；不代表成交。')
            elif x.High>=actual+2*R: st.info('当日曾达到2R：可研究分批止盈或保护止损。')
            else: st.write('本日未触发上述条件。')
    st.caption('日线数据采用复权 OHLC；真实订单价格须核对券商。当前纽约日期的数据一律排除，收盘后也要等次日才纳入。自动刷新仅在看板会话运行时生效。')

dashboard()
