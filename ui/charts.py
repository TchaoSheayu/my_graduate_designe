import streamlit as st
import plotly.graph_objects as go

TEAL = "#08796f"
COLORS = [TEAL, "#4466c4", "#cf6c23", "#823e98"]


def chart(title, df, x, series, *, bar=False, height=260, colors=COLORS, peaks=None):
    fig = go.Figure()
    for i, (field, name) in enumerate(series.items()):
        opts = dict(x=df[x].tolist(), y=df[field].tolist(), name=name,
                    hovertemplate="%{y:,.1f} 人次<extra>"+name+"</extra>")
        color = colors[i]
        if bar:
            fig.add_bar(**opts, marker_color=color)
        else:
            fig.add_scatter(**opts, mode="lines+markers" if len(df)<3 else "lines",
                            line=dict(color=color, width=2.7 if i==0 else 2),
                            fill="tozeroy" if len(series)==1 else None, fillcolor="rgba(8,121,111,0.09)")
    fig.update_layout(height=height, margin=dict(l=66,r=28,t=44 if len(series)>1 else 14,b=35), hovermode="x unified",
                      paper_bgcolor="white",plot_bgcolor="white",font=dict(color="#405569"),
                      legend=dict(orientation="h",y=1.02,yanchor="bottom"),
                      showlegend=len(series)>1)
    fig.update_yaxes(rangemode="tozero",gridcolor="#e5ebef",title="人次")
    ticks = df[x].tolist()[::max(1,(len(df)+6)//7)]
    fig.update_xaxes(showgrid=False, type="category", tickangle=0, tickvals=ticks,
                     ticktext=[v[5:] if x=="date" else v for v in ticks])
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if peaks is not None:
            fig.update_layout(margin_t=35)
            # 横轴用半小时编号，阶梯线覆盖整个时段，右端点为次日零点。
            for line in fig.data:
                line.update(x=list(range(49)), y=list(line.y)+[line.y[-1]], line_shape="hv",
                            hovertemplate="%{text} · %{y} 人次<extra></extra>",
                            text=df[x].tolist()+["24:00"])
            fig.update_xaxes(type="linear",range=[0,48],tickvals=list(range(0,49,6)),
                             ticktext=[f"{i:02d}:00" for i in range(0,25,3)])
            for name,(a,b) in peaks.items():
                fig.add_vrect(x0=a, x1=b, fillcolor="#efad32",opacity=.24,line_width=0,
                              layer="below",annotation_text=name,annotation_position="outside top")
        st.plotly_chart(fig, theme=None, alt=title, width="stretch", config={"displaylogo":False,"scrollZoom":False})


def cards(values):
    for col, (name, value) in zip(st.columns(len(values)), values):
        col.metric(name, value, border=True)


def download(data, label, filename):
    st.download_button(label, data.to_csv(index=False).encode("utf-8-sig"), filename,
                       "text/csv", on_click="ignore", icon=":material/download:")
