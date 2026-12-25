# dashboard for the offshore wind forecast: docs/index.html (live forecasts and their track record) and
# docs/backtest.html (2026, run once, with onshore and solar as tried but not beaten)
#   python dashboard.py

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ACCENT, GREEN, TEAL, RED = "#c0800c", "#15803d", "#1c7fb0", "#b91c1c"
INK, GREY, LINE, GRID, BEIGE = "#1c1917", "#78716c", "#e7e5e4", "#f0ece8", "#d6d3d1"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"
TARGETS = {"offshore": "Offshore wind"}
DELAY = 10
CODE_ICON = ('<svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="'
             'M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
             '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 '
             '1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
             '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 '
             '2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 '
             '2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 '
             '.21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8"/></svg>')


def local(t):
    return pd.DatetimeIndex(t).tz_localize("UTC").tz_convert("Europe/Copenhagen")


def mw(x):
    return f"{x:,.0f} MW"


def style(fig, height, legend_y=-0.18):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), font=dict(family=FONT, color=GREY, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        legend=dict(orientation="h", x=0, y=legend_y, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e7e5e4", font=dict(color=INK, family=FONT)))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, color=GREY)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BEIGE, color=GREY)
    return fig.to_html(full_html=False, include_plotlyjs=False, config=dict(displayModeBar=False, responsive=True))


def kpi(label, value, sub, accent):
    return (f"<div class='card kpi' style='--accent:{accent}'><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div><div class='kpi-sub'>{sub}</div></div>")


def card(title, body, note=""):
    return f"<div class='card'><div class='card-title'>{title}</div>{body}{note and f'<p class=note>{note}</p>'}</div>"


SCALED = ("Energinet's published forecast leaves out part of the offshore fleet, Thor among others. Scaled is that forecast "
          "times what was produced over what it said, both summed over the 60 days up to 10 days before.")


def scaled(energinet, actual):
    """energinet's forecast scaled to the whole fleet: output over its forecast in the 60 days up to 10 days before"""
    both = pd.concat([actual.rename("a"), energinet.rename("e")], axis=1).dropna()
    daily = both.groupby(local(both.index).date).sum()
    daily.index = pd.to_datetime(daily.index)
    ratio = (daily["a"].rolling("60D").sum() / daily["e"].rolling("60D").sum()).shift(DELAY, freq="D")
    ratio = ratio.reindex(pd.date_range(ratio.index.min(), ratio.index.max() + pd.Timedelta(days=DELAY))).ffill()
    days = pd.to_datetime(local(energinet.index).date)
    return energinet * ratio.reindex(days).to_numpy()


# charts shared by both pages

def trend_chart(f, window):
    """rolling mean absolute error by day: is the gap to energinet steady or changing"""
    d = f.assign(day=pd.to_datetime(local(f.index).date))
    err = pd.DataFrame({k: (d[k] - d["actual"]).abs() for k in ["forecast", "energinet", "energinet_scaled"]})
    daily = err.groupby(d["day"]).mean().rolling(window, min_periods=max(1, window // 2)).mean()
    fig = go.Figure()
    for k, name, color, dash in [("energinet", "Energinet, as published", GREY, "dot"),
                                 ("energinet_scaled", "Energinet, scaled", GREY, "solid"),
                                 ("forecast", "Ours", ACCENT, "solid")]:
        fig.add_trace(go.Scatter(x=daily.index, y=daily[k], name=name, mode="lines",
                                 line=dict(color=color, width=2.5 if k == "forecast" else 1.6, dash=dash),
                                 hovertemplate=f"{name}: %{{y:,.0f}} MW<extra></extra>"))
    fig.update_yaxes(ticksuffix=" MW", rangemode="tozero")
    return style(fig, 320)


def scatter_chart(f, cap):
    """forecast against what was produced, hour by hour: on the diagonal is a perfect forecast"""
    s = f.sample(min(len(f), 2500), random_state=1).sort_index()
    top = max(f["actual"].max(), f["forecast"].max(), f["energinet_scaled"].max()) * 1.03
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=BEIGE, dash="dash"),
                             hoverinfo="skip", showlegend=False))
    for k, name, color in [("energinet_scaled", "Energinet, scaled", GREY), ("forecast", "Ours", ACCENT)]:
        fig.add_trace(go.Scatter(x=s[k], y=s["actual"], name=name, mode="markers",
                                 marker=dict(color=color, size=4, opacity=0.35),
                                 hovertemplate=f"{name} %{{x:,.0f}} MW, produced %{{y:,.0f}} MW<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="forecast, MW", range=[0, top])
    fig.update_yaxes(title="produced, MW", range=[0, top])
    return style(fig, 360, -0.32)


def level_chart(f):
    """error by how much was forecast, as a share of the fleet: where on the power curve the misses are"""
    share = (f["forecast"] / f["cap"]).clip(0, 0.999)
    bins = (share * 10).astype(int) * 10
    err = pd.DataFrame({k: (f[k] - f["actual"]).abs() for k in ["forecast", "energinet_scaled"]})
    g = err.groupby(bins).mean()
    n = bins.value_counts().reindex(g.index)
    labels = [f"{b}-{b + 10}%" for b in g.index]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=g["energinet_scaled"], name="Energinet, scaled",
                         marker=dict(color=BEIGE, cornerradius=4), customdata=n,
                         hovertemplate="%{x}: %{y:,.0f} MW (%{customdata} hours)<extra></extra>"))
    fig.add_trace(go.Bar(x=labels, y=g["forecast"], name="Ours", marker=dict(color=ACCENT, cornerradius=4),
                         customdata=n, hovertemplate="%{x}: %{y:,.0f} MW (%{customdata} hours)<extra></extra>"))
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_xaxes(title="our forecast as a share of the fleet", tickangle=0)
    fig.update_yaxes(ticksuffix=" MW")
    return style(fig, 300, -0.32)


def hour_chart(f):
    """error by hour of the day, danish time"""
    h = local(f.index).hour
    g = pd.DataFrame({k: (f[k] - f["actual"]).abs() for k in ["forecast", "energinet_scaled"]}).groupby(h).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g["energinet_scaled"], name="Energinet, scaled",
                             line=dict(color=GREY, width=1.6), hovertemplate="%{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=g.index, y=g["forecast"], name="Ours", line=dict(color=ACCENT, width=2.5),
                             hovertemplate="%{y:,.0f} MW<extra></extra>"))
    fig.update_xaxes(title="hour, Danish time", dtick=3)
    fig.update_yaxes(ticksuffix=" MW", rangemode="tozero")
    return style(fig, 280, -0.32)


def gap(ours, other):
    d = 1 - ours / other
    return f"ours is {abs(d):.0%} {'lower' if d >= 0 else 'higher'}"


def scores(f):
    e = lambda k: (f[k] - f["actual"]).abs().mean()
    return e("forecast"), e("energinet"), e("energinet_scaled")


def error_bands(bt_f, live_f, cap):
    """5/25/75/95% of the miss at each output level, from the 2026 backtest. hours with a similar forecast
    (as a share of the fleet) are pooled: the miss is small near zero and full output, widest in between"""
    share = (bt_f["forecast"] / bt_f["cap"]).clip(0, 1).to_numpy()
    err = ((bt_f["actual"] - bt_f["forecast"]) / bt_f["cap"]).to_numpy()
    out = []
    for x in (live_f / cap).clip(0, 1):
        near = np.abs(share - x) <= 0.1
        q = np.quantile(err[near], [0.05, 0.25, 0.75, 0.95]) if near.sum() >= 50 else [np.nan] * 4
        out.append(np.clip((x + np.array(q)) * cap, 0, cap))
    return pd.DataFrame(out, index=live_f.index, columns=["q05", "q25", "q75", "q95"])


def bad_fleet(f):
    """days forecast with a fleet size far above the one before: bad hours in energinet's data. same limit as fleet() in improve.py"""
    caps = f.groupby(local(f.index).normalize().tz_localize(None))["cap"].first()
    bad, usual = [], caps.iloc[0]
    for day, cap in caps.items():
        if cap > 1.6 * usual:
            bad.append(day)
        else:
            usual = cap
    return caps[bad]


def bad_note(f):
    """what went wrong on those days, and the error without them"""
    bad = bad_fleet(f)
    if bad.empty:
        return ""
    day = local(f.index).normalize().tz_localize(None)
    usual = f["cap"][day < bad.index[0]].iloc[-1]
    ours, _, ens = scores(f[~day.isin(bad.index)])
    sizes = " and ".join(f"{c:,.0f}" for c in bad.unique())
    return (f"Shaded: Energinet's data had bad hours, so the fleet size came out as {sizes} MW instead of {usual:,.0f} and our "
            f"forecasts far too high. Such hours are now left out. Without those {len(bad)} days: ours {mw(ours)}, "
            f"Energinet scaled {mw(ens)}.")


def daily_chart(f):
    """mean absolute error per day; pale bars: scored on real-time output, settled numbers still to come"""
    d = f.assign(day=local(f.index).normalize().tz_localize(None))
    g = d.groupby("day").apply(lambda x: pd.Series({k: (x[k] - x["actual"]).abs().mean() for k in
                               ["forecast", "energinet", "energinet_scaled"]} | {"prov": x["provisional"].any()}))
    fig = go.Figure()
    for col, nm, c in [("energinet", "Energinet, as published", BEIGE), ("energinet_scaled", "Energinet, scaled", GREY),
                       ("forecast", "Ours", ACCENT)]:
        fig.add_trace(go.Bar(x=g.index, y=g[col], name=nm, marker=dict(color=c, cornerradius=3,
                             opacity=[0.45 if p else 1 for p in g["prov"]]),
                             hovertemplate=nm + " %{y:,.0f} MW<extra></extra>"))
    for day in bad_fleet(f).index:
        fig.add_vrect(x0=day - pd.Timedelta(hours=12), x1=day + pd.Timedelta(hours=12), fillcolor=RED, opacity=0.08, line_width=0)
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_xaxes(tickformat="%d %b")
    fig.update_yaxes(ticksuffix=" MW")
    note = bad_note(f)
    return style(fig, 280) + (note and f"<p class=note>{note}</p>") + ("<p class=note>Pale: scored on real-time output, settled numbers still to come.</p>"
                              if g["prov"].any() else "")


def last_day_chart(f):
    days = local(f.index).normalize()
    d = f[days == days.max()]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=local(d.index), y=d["actual"], name="Produced", line=dict(color=INK, width=2.5, shape="hv"),
                             hovertemplate="Produced %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=local(d.index), y=d["energinet"], name="Energinet, as published", line=dict(color=GREY, width=1.6,
                             dash="dot", shape="hv"), hovertemplate="Energinet %{y:,.0f} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=local(d.index), y=d["forecast"], name="Ours", line=dict(color=ACCENT, width=2.5, shape="hv"),
                             hovertemplate="Ours %{y:,.0f} MW<extra></extra>"))
    fig.update_yaxes(ticksuffix=" MW", rangemode="tozero")
    return style(fig, 280)



def today_card(name, lt, actual, bt_t):
    """today, as it happens: the forecast made yesterday before the auction, its range, and what the fleet has produced
    so far (energinet's real-time numbers). red: hours outside the 9-in-10 range"""
    today = pd.Timestamp.now(tz="Europe/Copenhagen").normalize().tz_localize(None)
    day = lt[lt["date"] == today]
    if len(day) < 20:
        return ""
    b = error_bands(bt_t, day["forecast"], day["cap"].iloc[0])
    a = actual.reindex(day.index)
    seen = a.notna()
    x = local(day.index)
    fig = go.Figure()
    for lo, hi, al, nm in [("q05", "q95", .10, "9 in 10 hours inside"), ("q25", "q75", .20, "Half the hours inside")]:
        fig.add_trace(go.Scatter(x=x, y=b[hi], line=dict(width=0, shape="hv"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=b[lo], line=dict(width=0, shape="hv"), fill="tonexty",
                                 fillcolor=f"rgba(192,128,12,{al})", name=nm, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=day["forecast"], name="Our forecast", line=dict(color=ACCENT, width=2.5, shape="hv"),
                             hovertemplate="Forecast %{y:,.0f} MW<extra></extra>"))
    out = seen & ((a < b["q05"]) | (a > b["q95"]))
    if seen.any():
        fig.add_trace(go.Scatter(x=x[seen.to_numpy()], y=a[seen], name="Produced", mode="lines+markers",
                                 line=dict(color=INK, width=2), marker=dict(size=7, color=np.where(out[seen], RED, "#ffffff"),
                                 line=dict(color=np.where(out[seen], RED, INK), width=1.8)),
                                 hovertemplate="Produced %{y:,.0f} MW<extra></extra>"))
    fig.update_yaxes(ticksuffix=" MW", rangemode="tozero")
    n, k = int(seen.sum()), int((seen & ~out).sum())
    made = pd.Timestamp(day["issued"].iloc[0]).tz_localize("UTC").tz_convert("Europe/Copenhagen")
    if n:
        sub = (f"<b>{k} of {n} hours</b> so far inside the 9-in-10 range. Produced {a[seen].sum():,.0f} MWh against "
               f"{day['forecast'][seen].sum():,.0f} forecast for the same hours.")
    else:
        sub = "No real-time output yet today."
    return card(f"Today, {today:%A %d %B}, as it happens", f"<p class=note style='margin:0 0 6px'>{sub}</p>" + style(fig, 300),
                f"Forecast made {made:%d %b %H:%M}, before the auction. Produced: Energinet's real-time numbers, "
                "updated every hour. Red: outside the range.")


# live page

bt_all = pd.read_csv("results/final_forecasts.csv", parse_dates=["time"]).set_index("time")
log = pd.read_csv("forecasts/live_forecasts.csv", parse_dates=["date", "time"]) \
    if Path("forecasts/live_forecasts.csv").exists() else pd.DataFrame(columns=["date", "time", "target", "forecast"])
prod = energinet = rt = None
if Path("data/dk1.duckdb").exists():
    con = duckdb.connect("data/dk1.duckdb", read_only=True)
    prod = con.execute("SELECT * FROM production ORDER BY time").df().set_index("time")
    energinet = con.execute("SELECT * FROM energinet ORDER BY time").df().set_index("time")
    tables = con.execute("SELECT table_name FROM information_schema.tables").df()["table_name"].tolist()
    if "production_rt" in tables:
        rt = con.execute("SELECT * FROM production_rt ORDER BY time").df().set_index("time")
    con.close()

live_tabs = {}
latest = log["date"].max() if len(log) else None
for t, name in TARGETS.items():
    lt = log[log["target"] == t].set_index("time").sort_index()
    blocks = []
    if latest is not None:
        day = lt[lt["date"] == latest]
        fig = go.Figure()
        if energinet is not None and energinet[t].reindex(day.index).notna().any():
            fig.add_trace(go.Scatter(x=local(day.index), y=energinet[t].reindex(day.index), name="Energinet, as published",
                                     line=dict(color=GREY, width=1.6, dash="dot", shape="hv"),
                                     hovertemplate="Energinet %{y:,.0f} MW<extra></extra>"))
        b = error_bands(bt_all[bt_all["target"] == t], day["forecast"], day["cap"].iloc[0])
        for lo, hi, a, nm in [("q05", "q95", .10, "9 in 10 hours inside"), ("q25", "q75", .20, "Half the hours inside")]:
            fig.add_trace(go.Scatter(x=local(day.index), y=b[hi], line=dict(width=0, shape="hv"), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=local(day.index), y=b[lo], line=dict(width=0, shape="hv"), fill="tonexty",
                                     fillcolor=f"rgba(192,128,12,{a})", name=nm, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=local(day.index), y=day["forecast"], name="Ours", line=dict(color=ACCENT, width=2.5,
                                 shape="hv"), customdata=b[["q05", "q95"]].to_numpy(),
                                 hovertemplate="Ours %{y:,.0f} MW, 9 in 10: %{customdata[0]:,.0f} to %{customdata[1]:,.0f}<extra></extra>"))
        fig.update_yaxes(ticksuffix=" MW", rangemode="tozero")
        made = pd.Timestamp(day["issued"].iloc[0]).tz_localize("UTC").tz_convert("Europe/Copenhagen")
        blocks.append("<div class='kpis'>" +
                      kpi(f"{name}, {latest:%a %d %b}", mw(day["forecast"].mean()), "average over the day", ACCENT) +
                      kpi("Highest hour", mw(day["forecast"].max()),
                          f"at {local(day.index)[day['forecast'].to_numpy().argmax()]:%H:%M}", ACCENT) +
                      kpi("Fleet size used", mw(day["cap"].iloc[0]), "highest hour in the 60 days before, used by our forecast", GREY) +
                      "</div>")
        blocks.append(card(f"Forecast for {latest:%A %d %B}, made {made:%d %b %H:%M} (Danish time)", style(fig, 320),
                           "LightGBM on ECMWF, ICON-EU and GFS weather, made before the noon auction. Energinet's forecast "
                           "is added when it is published, after the auction. How it works: Method tab."))
    if prod is not None:
        act_now = prod[t].combine_first(rt[t]) if rt is not None else prod[t]
        blocks.append(today_card(name, lt, act_now, bt_all[bt_all["target"] == t]))
    # track record: settled output where it is out (8-10 days late), real-time output until then
    done = pd.DataFrame()
    if prod is not None and len(lt):
        actual = prod[t]
        if rt is not None:
            actual = actual.combine_first(rt[t])
        done = lt[["forecast", "cap"]].join(actual.rename("actual"), how="inner")
        done["provisional"] = ~done.index.isin(prod[t].dropna().index)
        done["energinet"] = energinet[t].reindex(done.index)
        done["energinet_scaled"] = scaled(energinet[t], prod[t]).reindex(done.index)
        done = done.dropna(subset=["forecast", "actual", "energinet"])
        done["energinet_scaled"] = done["energinet_scaled"].fillna(done["energinet"])
    if len(done) >= 24:
        ours, en, ens = scores(done)
        days = local(done.index).normalize()
        n, k = len(days.unique()), len(days[done["provisional"]].unique())
        sub = f"{n} day{'s' * (n != 1)}" + (f", {k} provisional" if k else "")
        blocks.append("<div class='kpis'>" +
                      kpi("Our error since launch", mw(ours), sub, ACCENT) +
                      kpi("Energinet, as published", mw(en), gap(ours, en), GREY) +
                      kpi("Energinet, scaled", mw(ens), gap(ours, ens), GREY) + f"</div><p class=note style='margin:-24px 0 36px'>{SCALED}</p>")
        blocks.append("<div class='grid2'>" + card("Error each day", daily_chart(done)) +
                      card(f"Last day, {days.max():%a %d %b}", last_day_chart(done)) + "</div>")
        if n >= 14:
            blocks.append(card("Error by day, 7-day average", trend_chart(done, 7)))
        blocks.append(card("Forecast against what was produced, every live hour", scatter_chart(done, done["cap"])))
    else:
        blocks.append(card("Track record", "<p>Scored from the day after the first forecast: first with Energinet's "
                                           "real-time output, then with the settled numbers 8 to 10 days later.</p>"))
    live_tabs[name] = "".join(blocks)


# backtest page: 2026, run once

bt = pd.read_csv("results/final_forecasts.csv", parse_dates=["time"]).set_index("time")
fs = pd.read_csv("results/final_scores.csv").set_index("target")
bt_tabs = {}
for t, name in TARGETS.items():
    f = bt[bt["target"] == t]
    ours, en, ens = scores(f)
    r = fs.loc[t]
    verdict = ("Beaten: lower error than both, Diebold-Mariano p < 0.05" if r["beaten"] else
               f"Not beaten (p = {r['p_vs_energinet']:.2f} against the published forecast, "
               f"{r['p_vs_scaled']:.2f} against the scaled one)")
    month = f.groupby(local(f.index).strftime("%Y-%m")).apply(
        lambda g: pd.Series({k: (g[k] - g["actual"]).abs().mean() for k in ["forecast", "energinet_scaled"]}))
    figm = go.Figure()
    figm.add_trace(go.Bar(x=pd.to_datetime(month.index).strftime("%b"), y=month["energinet_scaled"],
                          name="Energinet, scaled", marker=dict(color=BEIGE, cornerradius=4),
                          hovertemplate="%{y:,.0f} MW<extra></extra>"))
    figm.add_trace(go.Bar(x=pd.to_datetime(month.index).strftime("%b"), y=month["forecast"], name="Ours",
                          marker=dict(color=ACCENT, cornerradius=4), hovertemplate="%{y:,.0f} MW<extra></extra>"))
    figm.update_layout(barmode="group")
    figm.update_yaxes(ticksuffix=" MW")
    bt_tabs[name] = (
        "<div class='kpis'>" +
        kpi("Our error", mw(ours), "mean absolute error per hour", ACCENT) +
        kpi("Energinet, as published", mw(en), gap(ours, en), GREY) +
        kpi("Energinet, scaled", mw(ens), gap(ours, ens), GREY) +
        "</div>" +
        card("Verdict", f"<p>{verdict}.</p>") +
        card("Is the gap steady? Error by day, 14-day average", trend_chart(f, 14),
             SCALED) +
        "<div class='grid2'>" +
        card("Forecast against what was produced (2,500 random hours)", scatter_chart(f, f["cap"]),
             "On the dashed line the forecast was exactly right.") +
        card("Where on the power curve the misses are", level_chart(f),
             "Error by how much we forecast, as a share of the fleet.") +
        "</div><div class='grid2'>" +
        card("Error by month", style(figm, 300)) +
        card("Error by hour of the day", hour_chart(f)) +
        "</div>")


# onshore and solar: tried on the same rules, not beaten, so not run live
names = {"onshore": "Onshore wind", "solar": "Solar", "offshore": "Offshore wind"}
rows = "".join(
    f"<tr><td>{names[t]}</td><td class=n>{mw(r['ours'])}</td><td class=n>{mw(r['energinet'])}</td>"
    f"<td class=n>{mw(r['energinet_scaled'])}</td><td>{'yes' if r['beaten'] else 'no'}</td></tr>"
    for t, r in fs.loc[["offshore", "onshore", "solar"]].iterrows())
TRIED = card("Also tried: onshore wind and solar",
             "<table><tr><th>2026, mean absolute error</th><th class=n>Ours</th><th class=n>Energinet</th>"
             f"<th class=n>Energinet scaled</th><th>Beaten</th></tr>{rows}</table>",
             "The same rules and the same weather were used for all three. Onshore was lower than Energinet's "
             "published forecast but not significantly (p = 0.06), and behind it scaled to the fleet. Solar was "
             "behind both. Energinet knows every wind farm and solar plant and forecasts later, so only offshore, "
             "where its forecast misses part of the fleet, runs live.")
if Path("results/value.csv").exists():
    val = pd.read_csv("results/value.csv").set_index("forecast").rename(index={"Energinet, scaled to the fleet": "Energinet, scaled"})
    order = ["Ours", "Energinet, scaled", "Energinet, as published"]
    cols = [ACCENT, GREY, BEIGE]

    def vbar(col, fmt, suffix):
        fig = go.Figure(go.Bar(x=val.loc[order, col], y=order, orientation="h", marker=dict(color=cols, cornerradius=4),
                               text=[fmt(v) for v in val.loc[order, col]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, val[col].max() * 1.3], ticksuffix=suffix)
        return style(fig, 200)

    bt_tabs["Offshore wind"] += ("<div class='grid2'>" +
        card("What the misses cost: imbalance bill per MWh produced", vbar("eur_per_mwh", lambda v: f"{v:.2f} €", " €"),
             "A wind farm that sells its forecast day-ahead settles the miss at the imbalance price. The average bill "
             "is about the same for all three: it depends on which way the grid leans, not on the size of the miss.") +
        card("How much the bill swings from day to day", vbar("daily_sd", lambda v: f"{v / 1000:,.0f} k€", ""),
             "Standard deviation of the daily bill for the whole fleet. A smaller miss means a steadier bill.") +
        "</div>")
bt_tabs["Offshore wind"] += TRIED
# capture price: what an offshore farm earns per mwh in the day-ahead market. capture.py, rules in its header
def capture_cards():
    import capture as cp
    live_html, bt_html = "", ""
    cl = Path("forecasts/capture_live.csv")
    if cl.exists():
        c = pd.read_csv(cl)
        nxt = c.iloc[-1]
        real = []
        try:
            px = cp.price_file("live/prices_dk1_live.csv")
            px["time"] = pd.to_datetime(px["time"], utc=True).dt.tz_localize(None)
            px = px.set_index("time")["price"]
            if prod is not None:
                act = prod["offshore"].combine_first(rt["offshore"]) if rt is not None else prod["offshore"]
                for _, r in c.iterrows():
                    hrs = pd.date_range(pd.Timestamp(r["date"]).tz_localize("Europe/Copenhagen"), periods=24, freq="h").tz_convert("UTC").tz_localize(None)
                    w, p_ = act.reindex(hrs), px.reindex(hrs)
                    if w.notna().all() and p_.notna().all():
                        real.append({"date": r["date"], "forecast": r["capture"], "real": cp.capture(w, p_), "day_avg": p_.mean()})
        except Exception as e:
            print("capture price scoring skipped:", e)
        kp = ("<div class='kpis'>" +
              kpi(f"Capture price, {pd.Timestamp(nxt['date']):%a %d %b}", f"{nxt['capture']:.0f} €", "per MWh offshore wind earns, forecast", ACCENT) +
              kpi("Day average price", f"{nxt['day_avg']:.0f} €", "the price forecast", GREY) +
              kpi("Ratio", f"{nxt['capture'] / nxt['day_avg']:.0%}", "of the day average", GREY) + "</div>")
        if real:
            rl = pd.DataFrame(real)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=rl["date"], y=rl["real"], name="Real capture price", marker=dict(color=BEIGE, cornerradius=4),
                                 hovertemplate="%{x}: real %{y:.0f} €<extra></extra>"))
            fig.add_trace(go.Scatter(x=rl["date"], y=rl["forecast"], name="Forecast before the auction", mode="markers",
                                     marker=dict(color=ACCENT, size=10, line=dict(color="#fff", width=1.5)),
                                     hovertemplate="%{x}: forecast %{y:.0f} €<extra></extra>"))
            fig.update_yaxes(ticksuffix=" €")
            live_html = kp + card(f"Capture price each day, mean miss {(rl['forecast'] - rl['real']).abs().mean():.0f} € over {len(rl)} days",
                                  style(fig, 280), "The day-ahead price weighted by what the offshore fleet produced. "
                                  "Forecast: our offshore forecast times the price forecast, saved before the auction.")
        else:
            live_html = kp + card("Capture price", "<p class=note>Scored once the first forecast day is over.</p>")
    tb = Path("results/capture_tests.csv")
    if tb.exists():
        t_ = pd.read_csv(tb).iloc[0]
        bk = pd.read_csv("results/capture_backtest.csv")
        names = ["Our wind forecast", "Energinet's wind forecast", "No wind forecast"]
        vals = [t_["mae_ours"], t_["mae_energinet"], t_["mae_no_wind_forecast"]]
        fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker=dict(color=[ACCENT, GREY, BEIGE], cornerradius=4),
                               text=[f"{v:.1f} €" for v in vals], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.1f} €<extra></extra>"))
        fig.update_yaxes(autorange="reversed"); fig.update_xaxes(range=[0, max(vals) * 1.3], ticksuffix=" €")
        bt_html = card(f"Capture price: mean miss per day, {t_['first']} to {t_['last']}", style(fig, 200),
                       f"All three use the same price forecast. Without a wind forecast: the price forecast's day average "
                       f"times the last 30 days' capture ratio. Ours misses {t_['gain']:.1f} € a day less (Diebold-Mariano "
                       f"p = {t_['dm_p']:.3f}). Energinet's forecast is published after the auction. Rules in capture.py.")
    return live_html, bt_html


cap_live, cap_bt = capture_cards()
live_tabs["Offshore wind"] += cap_live
bt_tabs["Offshore wind"] += cap_bt
live_tabs["Offshore wind"] += card("Why only offshore", "<p>Onshore wind and solar were tried with the same rules "
                                   "but didn't beat Energinet on 2026. See the <a href='backtest.html'>backtest</a>."
                                   "</p>")


# page

def render(title, tabs, link, foot=""):
    built = datetime.now(timezone.utc)
    nav = "".join(f"<button data-tab='t{i}'{' class=active' if i == 0 else ''}>{k}</button>" for i, k in enumerate(tabs))
    panes = "".join(f"<section id='t{i}'{' class=active' if i == 0 else ''}>{v}</section>"
                    for i, v in enumerate(tabs.values()))
    updated = pd.Timestamp(built).tz_convert("Europe/Copenhagen").strftime("%d %b %Y %H:%M")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="{PLOTLY_JS}"></script>
<style>
  html {{ background: #ffffff; }}
  body {{ margin: 0; min-height: 100vh; color: {INK}; font: 15px/1.55 {FONT}; background: #ffffff; }}
  header {{ padding: 16px 24px 0; border-bottom: 1px solid #e7e5e4; display: flex; flex-wrap: wrap; align-items: flex-end;
           gap: 6px 32px; }}
  header h1 {{ font-size: 18px; font-weight: 600; margin: 0 0 11px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 0 22px; }}
  nav button {{ font: 15px {FONT}; color: {GREY}; background: none; border: 0; border-bottom: 2px solid transparent;
               padding: 0 0 10px; margin-bottom: -1px; cursor: pointer; }}
  nav button:hover {{ color: {INK}; }}
  nav button.active {{ color: {INK}; border-bottom-color: {INK}; }}
  header .links {{ margin-left: auto; font-size: 14px; display: flex; align-items: center; gap: 18px; padding-bottom: 11px; }}
  header .links a {{ color: {GREY}; text-decoration: none; }}
  header .links a:hover {{ color: {INK}; }}
  header .links svg {{ display: block; fill: {GREY}; }}
  main {{ max-width: 1240px; margin: 0 auto; padding: 22px 24px 32px; }}
  section {{ display: none; }}
  section.active {{ display: block; }}
  .card {{ margin: 0 0 36px; min-width: 0; }}
  .card-title {{ font-size: 16px; font-weight: 600; margin: 0 0 8px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px 36px; margin: 0 0 36px; }}
  .kpis .card {{ margin: 0; }}
  .kpi-label {{ color: {GREY}; font-size: 14px; }}
  .kpi-value {{ font-size: 28px; line-height: 1.25; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ color: {GREY}; font-size: 13.5px; }}
  .grid2 {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0 44px; }}
  .grid2 > * {{ min-width: 0; }}
  @media (max-width: 900px) {{ .grid2 {{ grid-template-columns: 1fr; }} header .links {{ margin-left: 0; }} }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: left; padding: 7px 8px 7px 0; border-bottom: 1px solid #e7e5e4; }}
  th {{ color: {GREY}; font-weight: 500; font-size: 13px; }}
  .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
  p {{ color: #44403c; }}
  .note {{ color: {GREY}; font-size: 13.5px; max-width: 80ch; margin-bottom: 0; }}
  a {{ color: #9a5b06; text-underline-offset: 2px; }}
  footer {{ max-width: 1240px; margin: 0 auto; padding: 0 24px 28px; color: {GREY}; font-size: 13px; }}
  footer p {{ color: {GREY}; margin: 0 0 4px; max-width: 80ch; }}
{METHOD_CSS}  .stale {{ position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; background: #fef2f2; color: #991b1b;
           border-top: 1px solid #fecaca; font-size: 14px; padding: 10px 20px; text-align: center; }}
</style>
</head>
<body>
<header><h1>{title}</h1><nav>{nav}</nav>
<span class="links"><a href="https://jacobq.dk/">jacobq.dk</a>{link}<a href="https://github.com/jacobazu/dk1-renewables-forecasting" aria-label="GitHub">{CODE_ICON}</a></span></header>
<main>{panes}</main>
<footer>{foot}<p>Updated {updated} (Danish time). Data: Energi Data Service (Energinet), Open-Meteo.com (CC BY 4.0)</p></footer>
<div id="stale" class="stale" data-built="{built.isoformat()}" hidden></div>
<script>
(() => {{
  const el = document.getElementById("stale"), built = new Date(el.dataset.built);
  if (Date.now() - built > 30 * 3600 * 1000) {{
    el.textContent = "Not updated since " + built.toLocaleString("en-GB", {{ timeZone: "Europe/Copenhagen",
      day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }}) + " (Danish time). The daily update has not run.";
    el.hidden = false;
  }}
}})();
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {{
  document.querySelectorAll("nav button, section").forEach(e => e.classList.remove("active"));
  b.classList.add("active");
  document.getElementById(b.dataset.tab).classList.add("active");
  document.querySelectorAll("section.active .plotly-graph-div").forEach(g => Plotly.Plots.resize(g));
}});
</script>
</body>
</html>
"""


# method tab: the pipeline as boxes, then the facts

def step(n, title, body):
    return (f"<div class='step'><div class='num'>{n}</div><div><div class='st'>{title}</div>"
            f"<div class='sb'>{body}</div></div></div>")


ro = fs.loc["offshore"]
facts = [("Model", "LightGBM (gradient-boosted trees), absolute-error loss, 1,200 trees at learning rate 0.025"),
         ("Target", "Offshore output as a share of the fleet, times the fleet size"),
         ("Weather", "ECMWF's 00 UTC run from the morning before (ready about 07 UTC), plus ICON-EU and GFS. "
                     "Wind at 100 m and 10 m, direction, gusts and the spread over the points"),
         ("Points", "Horns Rev, Thor and Anholt at sea, plus six points over Jutland and Funen"),
         ("Fleet size", "The highest hourly output in the 60 days before, so new parks such as Thor are picked up"),
         ("Energinet, scaled", SCALED),
         ("Training", "All hours from March 2024 up to 10 days before the first of the month (settled output is "
                      "8-10 days late). Refit monthly"),
         ("Chosen on", "2025 only. Tested once on 2026, then frozen"),
         ("Scored by", "Mean absolute error per hour against Energinet's settled output; Energinet's own "
                       "day-ahead forecast as the yardstick")]
bars = go.Figure(go.Bar(x=[ro["ours"], ro["energinet_scaled"], ro["energinet"]],
                        y=["Ours", "Energinet, scaled", "Energinet, as published"], orientation="h",
                        marker=dict(color=[ACCENT, GREY, BEIGE], cornerradius=4),
                        text=[mw(v) for v in [ro["ours"], ro["energinet_scaled"], ro["energinet"]]],
                        textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:,.0f} MW<extra></extra>"))
bars.update_yaxes(autorange="reversed")
bars.update_xaxes(ticksuffix=" MW", range=[0, ro["energinet"] * 1.25])
live_tabs["Method"] = (
    "<div class='card'><div class='card-title'>How tomorrow's forecast is made, every morning</div><div class='flow'>" +
    step(1, "07:00", "ECMWF's morning run is out") +
    step(2, "10:07", "Weather at 9 points goes into the model") +
    step(3, "Share × fleet", "The model gives output as a share of the fleet") +
    step(4, "Saved", "Before the noon auction, never changed") +
    step(5, "Scored", "Real-time output the next day, settled numbers 8-10 days later") +
    "</div></div>" +
    "<div class='grid2'>" +
    card("The model", "<table class='facts'>" + "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in facts) + "</table>") +
    card("Backtest 2026: error per hour", style(bars, 220),
         "Lower is better. <a href='backtest.html'>Full backtest</a>.") +
    "</div>")
METHOD_CSS = """
  .flow { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; }
  @media (max-width: 900px) { .flow { grid-template-columns: 1fr; } }
  .step { display: flex; gap: 8px; align-items: baseline; }
  .step .num { color: #78716c; font-size: 14px; }
  .step .st { font-weight: 600; font-size: 14px; }
  .step .sb { color: #78716c; font-size: 13px; line-height: 1.35; }
  .facts th { width: 110px; vertical-align: top; }
"""


Path("docs").mkdir(exist_ok=True)
Path("docs/index.html").write_text(render("DK1 offshore wind forecast", live_tabs,
                                          "<a href='backtest.html'>Backtest</a>"), encoding="utf-8")
span = f"{local(bt.index).min():%d %b %Y} to {local(bt.index - pd.Timedelta(hours=1)).max():%d %b %Y}"
Path("docs/backtest.html").write_text(render(
    "DK1 offshore wind forecast: backtest", bt_tabs, "<a href='index.html'>Live page</a>",
    f"<p>Tested on {span}. The model was picked on earlier data, then run once. Each forecast used only weather out "
    f"before the auction.</p>"), encoding="utf-8")
print(f"docs/index.html: latest forecast {latest:%d %b %Y}" if latest is not None else "docs/index.html: no forecasts yet")
print(f"docs/backtest.html: {span}")
