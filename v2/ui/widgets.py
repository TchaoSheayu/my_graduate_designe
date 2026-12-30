import base64
from html import escape

import plotly.graph_objects as go
import streamlit as st

from .service import csv_bytes


def icon(svg):
    data = base64.b64encode(svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ').encode())
    return '<img alt="" src="data:image/svg+xml;base64,' + data.decode() + '">'


TEAL = "#09867e"
BLUE = "#3868b9"
GOLD = "#c67826"
NAVY = "#1e4059"
PALETTE = [TEAL,BLUE,GOLD,NAVY]
ICONS = [
    "M4 5h16v16H4z M8 3v5 M16 3v5 M4 11h16 M8 15h3",
    "M4 4h16v16H4z M4 10h16 M4 15h16 M10 4v16",
    "M2 20v-2a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v2 M9 3a4 4 0 1 1 0 8a4 4 0 1 1 0-8 M16 4q6 3 0 7 M18 14q4 1 4 6",
    "M4 19v-6 M10 19V6 M16 19v-9 M22 19V3"]


def tiles(items):
    html = ""
    for i,(label,value,unit) in enumerate(items):
        glyph = f"""<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="#08776f"
        stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="{ICONS[i%4]}"/></svg>"""
        html += f"""<div class="tile"><div class="name">{escape(label)}{icon(glyph)}</div>
        <div class="number"><strong>{escape(str(value))}</strong><small>{escape(unit)}</small></div></div>"""
    st.html('<div class="tiles">'+html+'</div>')


def panel(key):
    return st.container(border=True,key="panel_"+key)


def title(name, note=""):
    st.html(f'<div class="section"><b>{escape(name)}</b><span>{escape(note)}</span></div>')


def table(frame, alt, height="auto"):
    st.dataframe(frame,hide_index=True,alt=alt,height=height)


def download(frame, label, name):
    st.download_button(label,csv_bytes(frame),name+".csv","text/csv",icon=":material/download:",
                       on_click="ignore")


def plot(fig,alt,height=230,cartesian=True):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=6,r=12,t=10,b=6),
                      font=dict(family="Microsoft YaHei, sans-serif",size=12,color="#496577"),
                      legend=dict(orientation="h",y=1.04,x=0,yanchor="bottom"),
                      colorway=PALETTE,hoverlabel=dict(bgcolor="white"))
    if cartesian:
        fig.update_yaxes(gridcolor="#e5edf1",zerolinecolor="#ccdce3",rangemode="tozero",
                         tickformat=",.0f",automargin=True)
        fig.update_xaxes(showgrid=False,automargin=True)
    st.plotly_chart(fig,theme=None,alt=alt,config={"displayModeBar":False,"scrollZoom":False})


def curve(frame, series, alt, height=235, dates=False, spans=None):
    fig = go.Figure()
    x = frame.date if dates else list(range(48))
    for i,(col,name) in enumerate(series.items()):
        color = ([NAVY,GOLD,BLUE,TEAL] if len(series)==4 else PALETTE)[i]
        fig.add_scatter(x=x,y=frame[col],name=name,mode="lines",
                        line=dict(color=color,width=2.5,dash=["solid","dot","dash","solid"][i]),
                        fill="tozeroy" if len(series)==1 else None,fillcolor="rgba(9,134,126,.09)",
                        hovertemplate="%{y:,.1f} 人次<extra>%{fullData.name}</extra>")
    if dates:
        fig.update_xaxes(tickformat="%m/%d",nticks=8,hoverformat="%Y-%m-%d")
    else:
        ticks=list(range(0,48,6))
        fig.update_xaxes(tickvals=ticks,ticktext=[f"{i//2:02}:00" for i in ticks],range=[0,47])
        for trace in fig.data:
            trace.customdata=[f"{t//2:02}:{t%2*30:02}" for t in range(48)]
            trace.hovertemplate="%{customdata} · "+trace.hovertemplate
        for left,right in (spans or {}).values():
            fig.add_vrect(x0=left,x1=right,fillcolor=GOLD,opacity=.2,line_width=0,layer="below")
    fig.update_layout(hovermode="x unified" if dates else "x",showlegend=len(series)>1)
    plot(fig,alt,height)
