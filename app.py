"""Interactive dashboard for the freight rate model.

    python train_predict.py      # builds models/ artifacts (once)
    python validate.py           # builds reports/ backtest artifacts (once)
    streamlit run app.py
"""
from __future__ import annotations

import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import FEATURES, add_features, city_coordinates, clean, daily_market_context, haversine

ROOT = Path(__file__).resolve().parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"

# Reference categorical palette, first three slots (validated all-pairs for scatter use).
EQUIP_COLORS = {"Dry Van": "#257de0", "Reefer": "#f47230", "Flatbed": "#00b894"}
PRIMARY, MUTED, CRITICAL, TEXT2 = "#257de0", "#9c9c9c", "#ec4647", "#666666"
LOG_TICKS = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
QUARTER_ENDS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]

st.set_page_config(page_title="Freight Rate Model", layout="wide")


def style(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=78, b=10),
        font=dict(size=13, color="#191919"),
        title=dict(font=dict(size=15), y=0.985, yref="container", yanchor="top", x=0.01, xanchor="left"),
        hoverlabel=dict(bgcolor="white", font_size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def quarter_lines(fig: go.Figure, start=None, end=None) -> None:
    for q in QUARTER_ENDS:
        ts = pd.Timestamp(q)
        if (start is None or ts >= start) and (end is None or ts <= end):
            fig.add_vline(x=ts, line=dict(color=MUTED, dash="dot", width=1))


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner="Loading data…")
def load_data():
    train_raw = pd.read_csv(DATA / "train_test.csv")
    val_raw = pd.read_csv(DATA / "validation.csv")
    daily = daily_market_context(train_raw, val_raw)
    coords = city_coordinates(train_raw, val_raw)
    train = add_features(clean(train_raw, daily))
    val = add_features(clean(val_raw, daily))
    return train_raw, val_raw, train, val, daily, coords


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    with open(MODELS / "model.pkl", "rb") as fh:
        return pickle.load(fh)


@st.cache_data
def load_artifacts():
    return {
        "outliers": pd.read_csv(MODELS / "outlier_flags.csv"),
        "calendar": pd.read_csv(MODELS / "calendar_residual.csv", parse_dates=["date"]),
        "backtest": pd.read_csv(REPORTS / "backtest_predictions.csv"),
        "metrics": json.loads((REPORTS / "validation_metrics.json").read_text()),
        "val_pred": pd.read_csv(ROOT / "validation_predictions.csv"),
        "december": pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"]),
    }


required = [MODELS / "model.pkl", MODELS / "outlier_flags.csv", REPORTS / "backtest_predictions.csv"]
if missing := [str(p.relative_to(ROOT)) for p in required if not p.exists()]:
    st.error(f"Missing artifacts: {', '.join(missing)}. Run `python validate.py` and `python train_predict.py` first.")
    st.stop()

train_raw, val_raw, train, val, daily, coords = load_data()
model = load_model()
art = load_artifacts()
train = train.merge(art["outliers"], on="load_id", how="left")
train["rpm"] = train["posted_rate"] / train["distance"]
val = val.merge(art["val_pred"], on="load_id", how="left")
unseen_cities = sorted((set(val_raw.pickup) | set(val_raw.delivery)) - (set(train_raw.pickup) | set(train_raw.delivery)))
lane_distance = pd.concat([train_raw, val_raw]).groupby(["pickup", "delivery"]).distance.median()


def predict(frame: pd.DataFrame) -> np.ndarray:
    feats = add_features(clean(frame, daily))
    return np.exp(model.predict(feats[FEATURES]))


def load_rows(pickup, delivery, distance, equipment, weight, dates, mi=None) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({
        "pickup": [pickup] * n, "delivery": [delivery] * n,
        "pickup_lat": coords.loc[pickup, "lat"], "pickup_lon": coords.loc[pickup, "lon"],
        "delivery_lat": coords.loc[delivery, "lat"], "delivery_lon": coords.loc[delivery, "lon"],
        "distance": float(distance), "equipment": equipment, "weight": float(weight),
        "date": pd.to_datetime(dates),
        "market_index": np.nan if mi is None else mi,
    })


# ---------------------------------------------------------------- header
st.title("Freight Rate Prediction")
st.caption("HistGradientBoosting on log(rate) · additive calendar effects · forward-chaining validation")

bt = art["metrics"]["backtests"]["GBM + calendar, additive (chosen)"]
fold_mape = [v["clean_labels"]["MAPE_%"] for v in bt.values()]
fold_mae = [v["clean_labels"]["MAE"] for v in bt.values()]
k = st.columns(5)
k[0].metric("Training loads", f"{len(train):,}", "Jan–Oct 2025", delta_color="off", delta_arrow="off")
k[1].metric("Loads to predict", f"{len(val):,}", "Nov–Dec 2025", delta_color="off", delta_arrow="off")
k[2].metric("Backtest MAPE", f"{np.mean(fold_mape):.2f}%", f"folds: {fold_mape[0]:.2f}% / {fold_mape[1]:.2f}%", delta_color="off", delta_arrow="off")
k[3].metric("Backtest MAE", f"${np.mean(fold_mae):.0f}", "clean labels", delta_color="off", delta_arrow="off")
k[4].metric("Corrupted labels removed", f"{int(train.is_outlier.sum()):,}", f"{train.is_outlier.mean():.2%} of train", delta_color="off", delta_arrow="off")

tab_data, tab_val, tab_pred, tab_final = st.tabs(["Data explorer", "Validation", "Predict a load", "Final predictions"])

# ================================================================ DATA EXPLORER
with tab_data:
    c1, c2 = st.columns([3, 2])
    with c1:
        show_out = st.toggle("Show corrupted labels", value=True)
        sample = train if show_out else train[~train.is_outlier]
        sample = sample.sample(min(6000, len(sample)), random_state=0)
        fig = go.Figure()
        for eq, color in EQUIP_COLORS.items():
            s = sample[(sample.equipment == eq) & ~sample.is_outlier]
            fig.add_scattergl(x=s.distance, y=s.posted_rate, mode="markers", name=eq,
                              marker=dict(color=color, size=5, opacity=0.45),
                              customdata=s[["pickup", "delivery", "date"]].astype(str),
                              hovertemplate="%{customdata[0]} → %{customdata[1]}<br>%{customdata[2]}<br>%{x:.0f} mi · $%{y:,.0f}<extra>" + eq + "</extra>")
        if show_out:
            s = sample[sample.is_outlier]
            fig.add_scattergl(x=s.distance, y=s.posted_rate, mode="markers", name="Corrupted label",
                              marker=dict(color=CRITICAL, size=8, symbol="x"),
                              hovertemplate="%{x:.0f} mi · $%{y:,.0f}<extra>corrupted</extra>")
        fig.update_layout(title="Posted rate vs distance (6k-load sample)", xaxis_title="Distance (mi)", yaxis_title="Posted rate ($)")
        if st.toggle("Log scale", value=True):
            fig.update_xaxes(type="log", tickvals=LOG_TICKS, ticktext=[f"{v:,}" for v in LOG_TICKS])
            fig.update_yaxes(type="log", tickvals=LOG_TICKS, ticktext=[f"{v:,}" for v in LOG_TICKS])
        st.plotly_chart(style(fig, 430), width="stretch")
    with c2:
        clean_train = train[~train.is_outlier]
        fig = go.Figure()
        for eq, color in EQUIP_COLORS.items():
            fig.add_box(y=clean_train.loc[clean_train.equipment == eq, "rpm"], name=eq, marker_color=color,
                        boxpoints=False, line_width=1.5)
        fig.update_layout(title="Rate per mile by equipment (clean labels)", yaxis_title="$ / mile")
        fig.update_yaxes(range=[1.2, 4])
        st.plotly_chart(style(fig, 430, legend=False), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        cal = art["calendar"].set_index("date")["residual"] * 100
        fig = go.Figure()
        fig.add_scatter(x=cal.index, y=cal.values, mode="lines", name="Daily", line=dict(color=MUTED, width=1))
        fig.add_scatter(x=cal.index, y=cal.rolling(7, center=True).mean(), mode="lines", name="7-day mean",
                        line=dict(color=PRIMARY, width=2.5))
        quarter_lines(fig, end=cal.index.max())
        fig.update_layout(title="Calendar effect: rate residual after load + market features",
                          yaxis_title="Residual (%)", hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")
        st.caption("Each quarter ramps ~3% into its last day, then resets. December is a quarter end — the model carries this ramp forward.")
    with c2:
        mi_t = train.groupby("date").market_index.mean()
        mi_v = val.groupby("date").market_index.mean()
        fig = go.Figure()
        fig.add_scatter(x=mi_t.index, y=mi_t.values, mode="lines", name="train_test.csv", line=dict(color=PRIMARY, width=2))
        fig.add_scatter(x=mi_v.index, y=mi_v.values, mode="lines", name="validation.csv", line=dict(color=EQUIP_COLORS["Reefer"], width=2))
        fig.update_layout(title="market_index: a daily market level", yaxis_title="Daily mean market_index", hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")
        st.caption("Within-day std 0.025 vs 0.17 overall — so missing values are filled with the same-day mean.")

    c1, c2 = st.columns([2, 3])
    with c1:
        st.subheader("Data-quality issues")
        dq = pd.DataFrame([
            ("Corrupted rate labels", int(train.is_outlier.sum()), "—", "Removed (OOF |log residual| > 0.4)"),
            ("Negative weight", int((train_raw.weight < 0).sum()), int((val_raw.weight < 0).sum()), "abs() — sign error"),
            ("Missing weight", int(train_raw.weight.isna().sum()), int(val_raw.weight.isna().sum()), "Native NaN handling"),
            ("Missing market_index", int(train_raw.market_index.isna().sum()), int(val_raw.market_index.isna().sum()), "Same-day mean"),
            ("Weight = 47,500 cap", int((train_raw.weight.abs() == 47500).sum()), int((val_raw.weight.abs() == 47500).sum()), "Kept (legal cap)"),
            ("Cities unseen in training", 0, len(unseen_cities), "Coordinates, not city IDs"),
        ], columns=["Issue", "Train", "Validation", "Handling"])
        st.dataframe(dq, hide_index=True, width="stretch")
    with c2:
        r = train.oof_log_residual.clip(-2, 2)
        fig = go.Figure(go.Histogram(x=r, nbinsx=160, marker_color=PRIMARY, hovertemplate="residual %{x:.2f}<br>%{y} loads<extra></extra>"))
        for x in (-0.4, 0.4):
            fig.add_vline(x=x, line=dict(color=CRITICAL, dash="dash", width=1.5))
        fig.update_yaxes(type="log", title="Loads (log)")
        fig.update_layout(title="Out-of-fold log residuals — corrupted labels sit beyond ±0.4", xaxis_title="log(posted / predicted)", bargap=0)
        st.plotly_chart(style(fig, 330, legend=False), width="stretch")

# ================================================================ VALIDATION
with tab_val:
    st.markdown(
        "**Split design.** The real task trains on Jan–Oct and predicts Nov–Dec (months 2–3 of a quarter, through quarter end). "
        "Each fold copies that shape: **A** trains Jan–Apr → tests May–Jun, **B** trains Jan–Jul → tests Aug–Sep. "
        "Random K-fold would leak future market state."
    )
    rows = []
    for name, folds in art["metrics"]["backtests"].items():
        row = {"Model": name.replace(" (chosen)", " ✓ final")}
        for fold, res in folds.items():
            f = fold.split(":")[0]
            m = res["clean_labels"]
            row[f"{f} MAE ($)"] = round(m["MAE"], 1)
            row[f"{f} MAPE (%)"] = round(m["MAPE_%"], 2)
            row[f"{f} bias (%)"] = round(m["bias_%"], 2)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    ch = art["metrics"]["city_holdout"]
    st.caption(f"City holdout (8 random cities fully removed from training, 3 repeats): mean MAPE {ch['mean_MAPE_%']:.2f}% — "
               "the model generalises from coordinates, which matters because 8 validation cities are unseen.")

    ex = art["metrics"]["excluded_feature"]
    corr = pd.Series(ex["corr_with_log_distance"])
    aug = next(t for t in ex["walk_forward"] if t["test_months"] == [8, 8])
    fig = go.Figure(go.Bar(x=pd.to_datetime(corr.index).strftime("%b"), y=corr.values, width=0.6,
                           marker_color=[EQUIP_COLORS["Reefer"] if m >= "2025-11" else PRIMARY for m in corr.index],
                           text=[f"{v:+.2f}" for v in corr.values], textposition="outside",
                           hovertemplate="%{x}: %{y:+.2f}<extra></extra>"))
    fig.update_yaxes(range=[-1.1, 1.1])
    fig.update_layout(title="Why quote_signal is excluded: its correlation with distance flips by month (orange = months to predict)",
                      yaxis_title="Correlation")
    st.plotly_chart(style(fig, 320, legend=False), width="stretch")
    st.caption(f"August is the only training month that looks like Nov–Dec. Tested there (trained on Jan–Jul), MAPE is "
               f"{aug['with']['MAPE_%']:.2f}% with quote_signal and {aug['without']['MAPE_%']:.2f}% without it.")

    fold = st.radio("Fold", ["A", "B"], horizontal=True, format_func=lambda f: {"A": "A: May–Jun", "B": "B: Aug–Sep"}[f])
    b = art["backtest"].query("fold == @fold").merge(
        train[["load_id", "date", "posted_rate", "equipment", "distance"]], on="load_id")
    bc = b[~b.is_outlier].copy()
    bc["ape"] = (bc.predicted_rate - bc.posted_rate).abs() / bc.posted_rate * 100

    c1, c2 = st.columns(2)
    with c1:
        s = bc.sample(min(4000, len(bc)), random_state=0)
        fig = go.Figure()
        for eq, color in EQUIP_COLORS.items():
            e = s[s.equipment == eq]
            fig.add_scattergl(x=e.posted_rate, y=e.predicted_rate, mode="markers", name=eq,
                              marker=dict(color=color, size=5, opacity=0.5),
                              hovertemplate="actual $%{x:,.0f}<br>predicted $%{y:,.0f}<extra>" + eq + "</extra>")
        lim = [s.posted_rate.min() * 0.9, s.posted_rate.max() * 1.1]
        fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=MUTED, dash="dash", width=1), showlegend=False, hoverinfo="skip")
        fig.update_xaxes(type="log", title="Actual rate ($)", tickvals=LOG_TICKS, ticktext=[f"{v:,}" for v in LOG_TICKS])
        fig.update_yaxes(type="log", title="Predicted rate ($)", tickvals=LOG_TICKS, ticktext=[f"{v:,}" for v in LOG_TICKS])
        fig.update_layout(title=f"Predicted vs actual — fold {fold} (clean labels)")
        st.plotly_chart(style(fig, 420), width="stretch")
    with c2:
        d = bc.assign(date=pd.to_datetime(bc.date)).groupby("date").agg(actual=("posted_rate", "mean"), predicted=("predicted_rate", "mean"))
        fig = go.Figure()
        fig.add_scatter(x=d.index, y=d.actual, name="Actual (daily mean)", mode="lines", line=dict(color=MUTED, width=2))
        fig.add_scatter(x=d.index, y=d.predicted, name="Predicted (daily mean)", mode="lines", line=dict(color=PRIMARY, width=2.5))
        quarter_lines(fig, d.index.min(), d.index.max())
        fig.update_layout(title="Daily mean rate through the test window", yaxis_title="Rate ($)", hovermode="x unified")
        st.plotly_chart(style(fig, 420), width="stretch")

    c1, c2, c3 = st.columns(3)
    for col, key, title in (
        (c1, bc.equipment, "MAPE by equipment"),
        (c2, pd.cut(bc.distance, [0, 250, 500, 1000, 1500, 2000, 4000],
                    labels=["<250", "250–500", "500–1k", "1k–1.5k", "1.5k–2k", "2k+"]), "MAPE by distance (mi)"),
        (c3, pd.Categorical(pd.to_datetime(bc.date).dt.strftime("%b"),
                            categories=pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b"), ordered=True), "MAPE by month"),
    ):
        g = bc.groupby(key, observed=True).ape.mean()
        fig = go.Figure(go.Bar(x=g.index.astype(str), y=g.values, marker_color=PRIMARY, width=0.6,
                               text=[f"{v:.2f}%" for v in g.values], textposition="outside",
                               hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
        fig.update_layout(title=title, yaxis_title="MAPE (%)")
        fig.update_yaxes(range=[0, g.max() * 1.25])
        col.plotly_chart(style(fig, 300, legend=False), width="stretch")

# ================================================================ PREDICT
with tab_pred:
    cities = sorted(coords.index)
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        pickup = st.selectbox("Pickup", cities, index=cities.index("Lexington"))
        delivery = st.selectbox("Delivery", [c for c in cities if c != pickup],
                                index=[c for c in cities if c != pickup].index("Fort Wayne") if pickup != "Fort Wayne" else 0)
        equipment = st.selectbox("Equipment", list(EQUIP_COLORS))
    with c2:
        if (pickup, delivery) in lane_distance.index:
            default_dist, dist_note = float(lane_distance[(pickup, delivery)]), "median of historical loads on this lane"
        else:
            hav = float(haversine(coords.loc[pickup, "lat"], coords.loc[pickup, "lon"], coords.loc[delivery, "lat"], coords.loc[delivery, "lon"]))
            default_dist, dist_note = round(hav * 1.18, 1), "no history — straight-line × 1.18 road factor"
        distance = st.number_input("Distance (mi)", 50.0, 4000.0, round(default_dist, 1), step=5.0, help=dist_note)
        weight = st.slider("Weight (lb)", 1000, 47500, 32000, step=500)
        when = st.date_input("Date", date(2025, 12, 15), min_value=date(2025, 1, 1), max_value=date(2025, 12, 31))
    with c3:
        day = pd.Timestamp(when)
        mi_default = float(daily.market_index.get(day, daily.market_index.median()))
        override = st.toggle("Override market_index", help="By default: that day's mean across all loads")
        mi = st.slider("market_index", 0.6, 1.5, round(mi_default, 3), 0.005, disabled=not override)
        if not override:
            mi = mi_default
        rate = float(predict(load_rows(pickup, delivery, distance, equipment, weight, [day], mi))[0])
        m1, m2 = st.columns(2)
        m1.metric("Predicted rate", f"${rate:,.2f}")
        m2.metric("Rate per mile", f"${rate / distance:.2f}")
        if pickup in unseen_cities or delivery in unseen_cities:
            st.info("This lane involves a city never seen in training — the model relies on its coordinates.")

    # Same load across the year, with market_index at each day's level.
    days = pd.date_range("2025-01-01", "2025-12-31")
    curve = predict(load_rows(pickup, delivery, distance, equipment, weight, days))
    hist = train_raw[(train_raw.pickup == pickup) & (train_raw.delivery == delivery)].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    fig = go.Figure()
    fig.add_vrect(x0="2025-11-01", x1="2025-12-31", fillcolor="#f2f2f2", line_width=0, layer="below",
                  annotation_text="forecast window", annotation_position="top left", annotation_font_color=TEXT2)
    fig.add_scatter(x=days, y=curve, mode="lines", name="Model, this load by date", line=dict(color=PRIMARY, width=2.5),
                    hovertemplate="%{x|%b %d}: $%{y:,.2f}<extra></extra>")
    for eq, color in EQUIP_COLORS.items():
        h = hist[hist.equipment == eq]
        if len(h):
            fig.add_scatter(x=h.date, y=h.posted_rate, mode="markers", name=f"Historical {eq} loads",
                            marker=dict(color=color, size=9, line=dict(color="white", width=2)),
                            customdata=np.c_[h.distance, h.weight],
                            hovertemplate="%{x|%b %d}: $%{y:,.0f}<br>%{customdata[0]:.0f} mi · %{customdata[1]:,.0f} lb<extra>" + eq + "</extra>")
    fig.add_scatter(x=[day], y=[rate], mode="markers", name="Selected date",
                    marker=dict(color="#191919", size=12, symbol="diamond", line=dict(color="white", width=2)))
    quarter_lines(fig)
    fig.update_layout(title=f"{pickup} → {delivery} · {equipment} · {distance:.0f} mi · {weight:,} lb across 2025",
                      yaxis_title="Rate ($)")
    if len(hist):
        lo, hi = np.percentile(np.r_[curve, hist.posted_rate], [1, 99])
        fig.update_yaxes(range=[lo * 0.9, hi * 1.1])
    st.plotly_chart(style(fig, 440), width="stretch")
    st.caption("Historical markers are actual loads on this lane (any weight/distance; corrupted labels may appear far off the line). "
               "Dotted lines mark quarter ends.")

# ================================================================ FINAL PREDICTIONS
with tab_final:
    c1, c2 = st.columns([3, 2])
    with c1:
        city_loads = pd.concat([val.pickup, val.delivery]).value_counts()
        pts = coords.loc[city_loads.index].assign(loads=city_loads.values, unseen=lambda d: d.index.isin(unseen_cities))
        top = val.groupby(["pickup", "delivery"]).size().nlargest(60).reset_index(name="n")
        fig = go.Figure()
        for _, r in top.iterrows():
            fig.add_scattergeo(lon=[coords.loc[r.pickup, "lon"], coords.loc[r.delivery, "lon"]],
                               lat=[coords.loc[r.pickup, "lat"], coords.loc[r.delivery, "lat"]],
                               mode="lines", line=dict(color=MUTED, width=1), opacity=0.5,
                               hoverinfo="skip", showlegend=False)
        for unseen, name, color in ((False, "City seen in training", PRIMARY), (True, "City unseen in training", EQUIP_COLORS["Reefer"])):
            p = pts[pts.unseen == unseen]
            fig.add_scattergeo(lon=p.lon, lat=p.lat, mode="markers", name=name, text=p.index,
                               marker=dict(size=np.sqrt(p.loads) * 0.9, color=color, line=dict(color="white", width=1.5)),
                               customdata=p.loads, hovertemplate="%{text}<br>%{customdata} validation loads<extra></extra>")
        fig.update_geos(scope="usa", showland=True, landcolor="#f7f7f7", subunitcolor="#dddddd")
        fig.update_layout(title="Validation loads by city (lines: 60 busiest lanes)")
        st.plotly_chart(style(fig, 460), width="stretch")
        st.caption("Coordinates in the data are jittered, so some cities plot off their true location.")
    with c2:
        fig = go.Figure()
        for eq, color in EQUIP_COLORS.items():
            fig.add_histogram(x=val.loc[val.equipment == eq, "predicted_rate"], name=eq, marker_color=color,
                              xbins=dict(size=200), marker_line=dict(color="white", width=1))
        fig.update_layout(barmode="stack", bargap=0, legend_traceorder="normal", title="Distribution of the 12,000 predictions (stacked)", xaxis_title="Predicted rate ($)", yaxis_title="Loads")
        st.plotly_chart(style(fig, 460), width="stretch")

    dec = art["december"]
    fig = go.Figure()
    fig.add_scatter(x=dec.date, y=dec.predicted_rate, mode="lines+markers", line=dict(color=PRIMARY, width=2.5),
                    marker=dict(size=8, color=PRIMARY, line=dict(color="white", width=2)),
                    hovertemplate="%{x|%a %b %d}: $%{y:,.2f}<extra></extra>")
    fig.update_layout(title="Fixed December chart — Lexington → Fort Wayne · 360 mi · Dry Van · 32,000 lb", yaxis_title="Predicted rate ($)")
    st.plotly_chart(style(fig, 360, legend=False), width="stretch")
    st.caption(f"Range ${dec.predicted_rate.min():,.0f}–${dec.predicted_rate.max():,.0f}. Upward drift = Q4 level + quarter-end ramp; "
               "the weekly wiggle is December's daily market_index.")

    lookup = st.text_input("Look up a validation load_id", placeholder="TE-000001")
    if lookup:
        row = val[val.load_id == lookup.strip()]
        if row.empty:
            st.warning("No such load_id.")
        else:
            st.dataframe(row[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date",
                              "market_index", "quote_signal", "predicted_rate"]], hide_index=True, width="stretch")
    st.download_button("Download validation_predictions.csv", art["val_pred"].to_csv(index=False),
                       "validation_predictions.csv", "text/csv")
