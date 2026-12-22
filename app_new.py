"""CashFlow AI: single-engine FMCG cash-flow and working-capital app (Streamlit)."""
import difflib
import html
import re
import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

H, TOL, MIN_MONTHS = 13, 1.0, 6.0
GATE_MSG = "WARNING: Your data is not enough for forecasting and better results. Please upload at least 6 months of historical data."
INK, TEAL, CORAL, GOLD, PALE = "#102a2e", "#0f766e", "#e4572e", "#e9a100", "#b7d8d3"
DAY = pd.Timedelta(days=1)

# =====================================================================
# 1. DATA: resilient column mapper + validation
# =====================================================================
_ID = ["invoice_id", "invoice_no", "invoice_number", "inv_no", "inv_id", "bill_id", "bill_no", "bill_number", "voucher_no", "doc_no", "document_no", "id", "number"]
_PARTY = ["retailer", "customer", "customer_name", "party", "party_name", "client", "shop", "outlet", "supplier", "supplier_name", "vendor", "vendor_name", "name", "particulars"]
_AMT = ["amount", "total", "net_amount", "invoice_amount", "bill_amount", "payment_amount", "amt", "value", "paid_amount", "debit", "credit"]
_DUE = ["due_date", "due", "payment_due", "due_on", "maturity_date"]
_PID = ["payment_id", "receipt_id", "receipt_no", "payment_no", "voucher_no", "txn_id", "transaction_id", "id"]
_REF = _ID + ["ref", "reference", "against_invoice", "against_bill"]
SCHEMA = {
    "sales": ("Sales invoices", {"id": _ID, "party": _PARTY, "date": ["invoice_date", "date", "doc_date", "voucher_date", "posting_date"], "due": _DUE, "amount": _AMT}, ["date", "amount"]),
    "cust_pay": ("Customer payments", {"id": _PID, "ref": _REF, "date": ["payment_date", "receipt_date", "date", "voucher_date"], "amount": _AMT}, ["ref", "date", "amount"]),
    "bills": ("Supplier bills", {"id": _ID, "party": _PARTY, "date": ["bill_date", "date", "doc_date", "voucher_date", "posting_date"], "due": _DUE, "amount": _AMT}, ["date", "amount"]),
    "sup_pay": ("Supplier payments", {"id": _PID, "ref": _REF, "date": ["payment_date", "date", "voucher_date"], "amount": _AMT}, ["ref", "date", "amount"]),
    "expenses": ("Operating expenses", {"id": ["expense_id", "id", "voucher_no"], "category": ["category", "head", "expense_head", "account", "ledger", "description", "particulars"],
                                        "date": ["date", "expense_date", "voucher_date"], "amount": _AMT}, ["date", "amount"]),
}
CANON = {"sales": ["id", "party", "date", "due", "amount"], "bills": ["id", "party", "date", "due", "amount"],
         "cust_pay": ["id", "ref", "date", "amount"], "sup_pay": ["id", "ref", "date", "amount"], "expenses": ["id", "category", "date", "amount"]}


def _hn(c):
    return re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_")


def map_cols(df, fields):
    cols, out, used = {_hn(c): c for c in df.columns}, {}, set()
    for f, syn in fields.items():
        hit = next((s for s in syn if s in cols and cols[s] not in used), None)
        if hit is None:
            hit = next((k for k in cols if cols[k] not in used and difflib.get_close_matches(k, syn, 1, 0.85)), None)
        if hit:
            out[f] = cols[hit]
            used.add(cols[hit])
    return out


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")


def to_dt(s):
    def p(dayfirst):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
            except (TypeError, ValueError):
                return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
    a, b = p(False), p(True)
    return (b if b.notna().sum() > a.notna().sum() else a).dt.normalize()


def _empty(key):
    return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c in ("date", "due") else "float64" if c == "amount" else "object") for c in CANON[key]})


def _nid(s):
    return s.astype(str).str.strip().str.upper().str.replace(r"\s+", "", regex=True).replace({"NAN": np.nan, "": np.nan, "NONE": np.nan})


def load_and_validate_data(raw):
    """Maps columns, parses dates/amounts, fixes ids and due dates, links payments to documents. Returns (data, issues)."""
    data, issues = {}, []
    for key, (label, fields, req) in SCHEMA.items():
        df = raw.get(key)
        if df is None or not len(df):
            data[key] = _empty(key)
            continue
        m = map_cols(df, fields)
        miss = [f for f in req if f not in m]
        if miss:
            issues.append(("error", f"{label}: no column found for {', '.join(miss)}; table skipped."))
            data[key] = _empty(key)
            continue
        d = pd.DataFrame({f: df[c].to_numpy() for f, c in m.items()}).reindex(columns=CANON[key])
        d["amount"], d["date"] = to_num(d["amount"]), to_dt(d["date"])
        n0 = len(d)
        d = d[d["amount"].gt(0) & d["date"].notna()].copy()
        if n0 - len(d):
            issues.append(("warning", f"{label}: {n0 - len(d)} row(s) dropped (bad date or non-positive amount)."))
        ids = _nid(d["id"])
        gap = ids.isna()
        ids[gap] = [f"AUTO-{key}-{i}" for i in range(int(gap.sum()))]
        d["id"] = ids
        for c in ("party", "category"):
            if c in d:
                t = d[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
                d[c] = t.where(~t.str.lower().isin(["nan", "", "none"]), np.nan)
        if key in ("sales", "bills"):
            dup = d.duplicated("id")
            if dup.any():
                issues.append(("warning", f"{label}: {int(dup.sum())} duplicate id(s) removed."))
            d = d[~dup].copy()
            d["due"] = to_dt(d["due"])
            if d["due"].isna().any():
                issues.append(("info", f"{label}: {int(d['due'].isna().sum())} missing due date(s) set to date + 30 days."))
            d["due"] = d["due"].fillna(d["date"] + 30 * DAY)
            d["due"] = d["due"].where(d["due"] >= d["date"], d["date"])
            d["party"] = d["party"].fillna("Unknown")
        elif key in ("cust_pay", "sup_pay"):
            docs = data["sales" if key == "cust_pay" else "bills"]
            d["ref"] = _nid(d["ref"])
            ok = d["ref"].isin(docs["id"])
            if (~ok).any():
                issues.append(("warning", f"{label}: {int((~ok).sum())} payment(s) match no invoice/bill and are ignored."))
            d = d[ok].drop_duplicates(["id", "ref", "date", "amount"]).copy()
        else:
            d["category"] = d["category"].fillna("Other")
        data[key] = d.reset_index(drop=True)
    return data, issues


def date_bounds(data):
    ds = pd.concat([data[k]["date"] for k in data if len(data[k])] or [pd.Series(dtype="datetime64[ns]")])
    return (ds.min(), ds.max()) if len(ds) else (None, None)


def span_months(data, asof):
    ds = pd.concat([data[k]["date"] for k in data if len(data[k])])
    ds = ds[ds <= asof]
    return (ds.max() - ds.min()).days / 30.4375 if len(ds) else 0.0


# =====================================================================
# 2. LEDGER STATE + PARTY PRIORITIES
# =====================================================================
def doc_state(docs, pays, o):
    """Invoices or bills as known on date o: paid, balance, settled date, days overdue."""
    d = docs[docs["date"] <= o].copy()
    p = pays[(pays["date"] <= o) & pays["ref"].isin(d["id"])].sort_values("date").copy()
    d["paid"] = d["id"].map(p.groupby("ref")["amount"].sum()).fillna(0.0)
    d["bal"] = (d["amount"] - d["paid"]).clip(lower=0)
    p["cum"] = p.groupby("ref")["amount"].cumsum()
    p["tot"] = p["ref"].map(d.set_index("id")["amount"])
    done = p[p["cum"] >= p["tot"] - TOL].groupby("ref")["date"].min()
    d["settled"] = pd.to_datetime(d["id"].map(done))
    d["is_open"] = d["bal"] > TOL
    d["overdue"] = np.where(d["is_open"], (o - d["due"]).dt.days.clip(lower=0), 0)
    return d


def delay_table(d):
    """Per-party payment delay distribution (days after due date): median, IQR, 90th percentile."""
    s = d[d["settled"].notna() & (d["due"] > d["date"])].assign(delay=lambda x: (x["settled"] - x["due"]).dt.days)
    g = s.groupby("party")["delay"]
    return pd.DataFrame({"med": g.median(), "q25": g.quantile(.25), "q75": g.quantile(.75), "q90": g.quantile(.9), "n": g.size()}), s


def _norm(s):
    return s / s.max() if len(s) and s.max() > 0 else s * 0


def compute_party_priorities(data, asof):
    """Who to collect from first (delay risk x balance) and who to pay first (due urgency x amount)."""
    inv, bl = doc_state(data["sales"], data["cust_pay"], asof), doc_state(data["bills"], data["sup_pay"], asof)
    dt, s = delay_table(inv)
    gmed = float(s["delay"].median()) if len(s) else 0.0
    o = inv[inv["is_open"]].assign(w=lambda x: x["bal"] * x["overdue"])
    r = o.groupby("party").agg(balance=("bal", "sum"), w=("w", "sum"), oldest=("overdue", "max"), n=("id", "count")).reset_index()
    r["overdue_days"] = r["w"] / r["balance"]
    r["exp_delay"] = r["party"].map(dt["med"]).fillna(gmed)
    r["iqr"] = (r["party"].map(dt["q75"]) - r["party"].map(dt["q25"])).fillna(0.0)
    r["delay_days"] = np.maximum(r["overdue_days"], r["exp_delay"])
    r["risk"] = 100 * (0.45 * _norm(r["balance"]) + 0.35 * _norm(r["overdue_days"]) + 0.20 * _norm(r["exp_delay"] + r["iqr"] / 2))
    hi_b, hi_d = r["balance"] >= r["balance"].median(), r["delay_days"] >= 15
    r["quadrant"] = np.select([hi_b & hi_d, ~hi_b & hi_d, hi_b & ~hi_d], ["Visit now", "Phone follow-up", "Watch closely"], "Routine")
    b = bl[bl["is_open"]].copy()
    b["days_to_due"] = (b["due"] - asof).dt.days
    sp = b.groupby("party").agg(balance=("bal", "sum"), days_to_due=("days_to_due", "min"), n=("id", "count")).reset_index()
    sp["urgency"] = 100 * (0.5 * _norm(sp["balance"]) + 0.5 / (1 + sp["days_to_due"].clip(lower=0) / 7))
    return dict(ret=r.sort_values("risk", ascending=False).reset_index(drop=True), sup=sp.sort_values("urgency", ascending=False).reset_index(drop=True),
                inv=inv, bills=bl, delays=dt)


# =====================================================================
# 3. UNIFIED FORECAST ENGINE (layers A, B, C + walk-forward D)
# =====================================================================
def weekly(data, asof):
    """Weekly cash history on a grid anchored at as-of (net = change in cash balance, the differenced target)."""
    start = min(data[k]["date"].min() for k in data if len(data[k]))
    N = max(int((asof - start).days // 7), 1)

    def wk(df):
        d = df[df["date"] <= asof]
        return d.groupby((asof - d["date"]).dt.days // 7)["amount"].sum().reindex(range(N), fill_value=0.0).to_numpy()[::-1]
    idx = pd.DatetimeIndex([asof - 7 * k * DAY for k in range(N)][::-1])
    W = pd.DataFrame({"inn": wk(data["cust_pay"]), "out": wk(data["sup_pay"]) + wk(data["expenses"])}, index=idx)
    W["net"] = W["inn"] - W["out"]
    return W


def _samples(d):
    s = d[d["settled"].notna() & (d["due"] > d["date"])]
    dl = (s["settled"] - s["due"]).dt.days
    return {p: g.to_numpy() for p, g in dl.groupby(s["party"])}, (dl.to_numpy() if len(dl) else np.array([0]))


def _spread(open_docs, by, gl, o, D):
    """Layer A: each open document is spread over that party's own historical delay distribution (conditional on being still unpaid)."""
    out = np.zeros(D)
    for x in open_docs.itertuples():
        sm_ = by.get(x.party)
        sm_ = sm_ if sm_ is not None and len(sm_) >= 3 else gl
        off = ((x.due - o).days + sm_).astype(int)
        off = off[off >= 1]
        if not len(off):
            off = np.arange(1, 15)
        keep = off[off <= D]
        np.add.at(out, keep - 1, x.bal / len(off))
    return out


def _lag_profile(docs, pays, o):
    p = pays[pays["date"] <= o].merge(docs[["id", "date"]].rename(columns={"id": "ref", "date": "dd"}), on="ref")
    lag, f = (p["date"] - p["dd"]).dt.days // 7, np.zeros(H)
    for k in range(H):
        cut = o - 7 * (k + 1) * DAY
        base = docs.loc[docs["date"] <= cut, "amount"].sum()
        if base > 0:
            f[k] = p.loc[(lag == k) & (p["dd"] <= cut), "amount"].sum() / base
    return f


def _new_business(docs, pays, o):
    S = docs[(docs["date"] <= o) & (docs["date"] > o - 56 * DAY)]["amount"].sum() / 8
    f = _lag_profile(docs, pays, o)
    return np.repeat(np.array([S * f[:w + 1].sum() for w in range(H)]) / 7, 7)


def _expenses_daily(ex, o, D):
    out, ex = np.zeros(D), ex[ex["date"] <= o]
    days = pd.date_range(o + DAY, periods=D)
    for _, g in ex.groupby("category"):
        g = g.sort_values("date")
        if len(g) >= 3 and g["date"].diff().dt.days.median() >= 25:       # fixed monthly obligation (rent, salaries, taxes)
            out += (days.day == min(int(g["date"].dt.day.median()), 28)) * float(g["amount"].tail(3).median())
        else:
            out += g.loc[g["date"] > o - 56 * DAY, "amount"].sum() / 56
    return out


def origin_ctx(data, o):
    """Layer A at origin o: deterministic ledger flows by due date + party delay quantiles + fixed obligations + new-business run-rate."""
    D = 7 * H
    inv, bl = doc_state(data["sales"], data["cust_pay"], o), doc_state(data["bills"], data["sup_pay"], o)
    (bi, gi), (bb, gb) = _samples(inv), _samples(bl)
    in_d = _spread(inv[inv["is_open"]], bi, gi, o, D) + _new_business(data["sales"], data["cust_pay"], o)
    out_d = _spread(bl[bl["is_open"]], bb, gb, o, D) + _new_business(data["bills"], data["sup_pay"], o) + _expenses_daily(data["expenses"], o, D)
    ar, ap = inv[inv["is_open"]], bl[bl["is_open"]]
    due = lambda d, h: float(d.loc[(d["due"] > o + 7 * (h - 1) * DAY) & (d["due"] <= o + 7 * h * DAY), "bal"].sum())
    w = lambda a: a.reshape(H, 7).sum(1)
    return dict(in_d=in_d, out_d=out_d, a_in=w(in_d), a_out=w(out_d), a_net=w(in_d - out_d),
                ar_due=np.array([due(ar, h) for h in range(1, H + 1)]), ap_due=np.array([due(ap, h) for h in range(1, H + 1)]),
                ar_late=float(ar.loc[ar["due"] <= o, "bal"].sum()), ap_late=float(ap.loc[ap["due"] <= o, "bal"].sum()))


FC = ["h", "lag1", "lag2", "lag3", "lag4", "m4", "sd4", "m8", "in4", "out4", "a_in", "a_out", "a_net", "ar_due", "ap_due", "ar_late", "ap_late", "dom", "wom", "crosses"]


def feat_rows(W, i, c):
    n, o = W["net"].to_numpy()[:i + 1], W.index[i]
    lag = lambda k: n[-k] if len(n) >= k else np.nan
    base = dict(lag1=lag(1), lag2=lag(2), lag3=lag(3), lag4=lag(4), m4=n[-4:].mean(), sd4=n[-4:].std(), m8=n[-8:].mean(),
                in4=W["inn"].to_numpy()[max(0, i - 3):i + 1].mean(), out4=W["out"].to_numpy()[max(0, i - 3):i + 1].mean(),
                ar_late=c["ar_late"], ap_late=c["ap_late"], origin=i)
    rows = []
    for h in range(1, H + 1):
        te = o + 7 * h * DAY
        rows.append(dict(base, h=h, tidx=i + h, a_in=c["a_in"][h - 1], a_out=c["a_out"][h - 1], a_net=c["a_net"][h - 1], ar_due=c["ar_due"][h - 1],
                         ap_due=c["ap_due"][h - 1], dom=te.day, wom=(te.day - 1) // 7, crosses=int(te.month != (te - 6 * DAY).month)))
    return rows


def layer_b(R, W, i):
    """Layer B: HistGradientBoosting on the differenced target (weekly change in cash); cash level is rebuilt by cumulative sum later."""
    tr = R[(R["origin"] < i) & (R["tidx"] <= i)]
    if len(tr) < 40:
        return np.full(H, np.nan)
    y = W["net"].to_numpy()[tr["tidx"].to_numpy()]
    sc = max(float(np.abs(y).mean()), 1.0)
    mdl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.06, max_iter=150, min_samples_leaf=8, l2_regularization=1.0, random_state=0)
    mdl.fit(tr[FC], y / sc)
    return mdl.predict(R.loc[R["origin"] == i, FC]) * sc


def _cal_x(ends):
    return np.column_stack([(ends.month != (ends - 6 * DAY).month).astype(int), np.sin(2 * np.pi * ends.day / 30.4375), np.cos(2 * np.pi * ends.day / 30.4375)])


def layer_c(data, W, i):
    """Layer C: SARIMAX with month-end/cycle terms and scheduled due-date amounts as exogenous regressors; calendar decomposition fallback."""
    o, eh = W.index[i], W.index[:i + 1]
    ends = eh.append(pd.DatetimeIndex([o + 7 * h * DAY for h in range(1, H + 1)]))
    y = W["net"].to_numpy()[:i + 1]
    sc = max(float(np.abs(y).mean()), 1.0)
    due = lambda docs: np.array([docs.loc[(docs["date"] <= o) & (docs["due"] > e - 7 * DAY) & (docs["due"] <= e), "amount"].sum() for e in ends])
    X = np.column_stack([_cal_x(ends), due(data["sales"]) / sc, due(data["bills"]) / sc])
    try:
        if sm is None or len(y) < 10:
            raise RuntimeError
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.tsa.SARIMAX(y / sc, exog=X[:i + 1], order=(1, 0, 0), trend="c", enforce_stationarity=False).fit(disp=False, maxiter=60)
            f = np.asarray(res.forecast(H, exog=X[i + 1:])) * sc
        if not np.isfinite(f).all() or np.abs(f).max() > 20 * np.abs(y).max() + 1:
            raise RuntimeError
        return f, True
    except Exception:
        means = pd.Series(y).groupby((eh.day - 1) // 7).mean()
        return np.array([means.get((e.day - 1) // 7, y.mean()) for e in ends[i + 1:]]), False


def _weights(hist):
    w = {}
    for k in "ABC":
        e = (hist["y"] - hist[k]).abs().dropna() if len(hist) else []
        if len(e) >= 5:
            w[k] = 1 / (float(np.mean(e)) + 1.0)
    return w


def _blend(comp, w):
    num, den = np.zeros(H), np.zeros(H)
    for k, v in comp.items():
        ok, wk = np.isfinite(v), (w.get(k, 0.0) if w else 1.0)
        num += np.where(ok, v, 0) * wk
        den += ok * wk
    return np.where(den > 0, num / np.maximum(den, 1e-9), comp["A"])


@st.cache_data(show_spinner="Running the unified forecast engine and walk-forward validation...")
def run_unified_engine(data, asof, opening, buffer):
    """One pipeline: A (ledger) + B (ML) + C (seasonal) blended by walk-forward error; bands and shortage odds from out-of-fold residuals."""
    asof = pd.Timestamp(asof).normalize()
    W = weekly(data, asof)
    N = len(W)
    C = {i: origin_ctx(data, W.index[i]) for i in range(4, N)}
    R = pd.DataFrame([r for i in C for r in feat_rows(W, i, C[i])])
    recs, final, net = [], None, W["net"].to_numpy()
    for i in range(8, N):
        comp = {"A": C[i]["a_net"], "B": layer_b(R, W, i)}
        comp["C"], ok_c = layer_c(data, W, i)
        hist = pd.DataFrame(recs, columns=["i", "h", "tidx", "y", "A", "B", "C", "E"])
        w = _weights(hist[hist["tidx"] <= i])
        E = _blend(comp, w)
        if i < N - 1:
            recs += [dict(i=i, h=h, tidx=i + h, y=net[i + h], A=comp["A"][h - 1], B=comp["B"][h - 1], C=comp["C"][h - 1], E=E[h - 1])
                     for h in range(1, min(H, N - 1 - i) + 1)]
        else:
            final = (comp, w, E, ok_c)
    comp, w, E, ok_c = final
    oof = pd.DataFrame(recs)
    err = (oof["y"] - oof["E"]).to_numpy() if len(oof) else np.array([])
    bucket = lambda h: 0 if h <= 2 else 1 if h <= 4 else 2 if h <= 8 else 3
    rng = np.random.default_rng(0)
    sims = np.zeros((2000, H))
    for h in range(1, H + 1):
        pool = oof.loc[oof["h"].map(bucket) == bucket(h), "y"] - oof.loc[oof["h"].map(bucket) == bucket(h), "E"] if len(oof) else pd.Series(dtype=float)
        pool = pool.to_numpy() if len(pool) >= 6 else err
        sims[:, h - 1] = rng.choice(pool, 2000) if len(pool) else 0.0
    path = float(opening) + np.cumsum(E[None, :] + sims, axis=1)
    cash = float(opening) + np.cumsum(E)
    dates = pd.DatetimeIndex([asof + 7 * h * DAY for h in range(1, H + 1)])
    c0 = C[N - 1]
    dn = c0["in_d"] - c0["out_d"] + np.repeat((E - c0["a_net"]) / 7, 7)
    metrics = None
    if len(oof):
        e = np.abs(err)
        metrics = dict(mae=float(e.mean()), rmse=float(np.sqrt((err ** 2).mean())), smape=float(100 * np.mean(2 * e / (np.abs(oof["y"]) + np.abs(oof["E"]) + 1.0))),
                       n=int(len(oof)), origins=int(oof["i"].nunique()), by_comp={k: float((oof["y"] - oof[k]).abs().mean()) for k in "ABC" if oof[k].notna().any()})
    return dict(asof=asof, opening=float(opening), dates=dates, net=E, cash=cash, p10=np.percentile(path, 10, axis=0), p90=np.percentile(path, 90, axis=0),
                prob=(path < buffer).mean(0), a_in=c0["a_in"], a_out=c0["a_out"], daily=pd.DataFrame({"Date": [asof + (d + 1) * DAY for d in range(7 * H)], "Net": dn}),
                metrics=metrics, weights=w, sarimax_ok=ok_c, weeks=N)


# =====================================================================
# 4. VISUALS
# =====================================================================
def fm(x, cur):
    a = abs(x)
    t = f"{a / 1e6:,.2f}M" if a >= 1e6 else f"{a / 1e3:,.0f}K" if a >= 1e3 else f"{a:,.0f}"
    return f"{'-' if x < 0 else ''}{cur} {t}"


def _lay(fig, h=340, **kw):
    fig.update_layout(template="none", height=h, margin=dict(l=52, r=12, t=30, b=36), paper_bgcolor="#fff", plot_bgcolor="#fff",
                      font=dict(family="Source Sans 3, Segoe UI, sans-serif", size=12, color=INK), legend=dict(orientation="h", y=1.12, x=0),
                      xaxis=dict(automargin=True, gridcolor="#e6eeed"), yaxis=dict(automargin=True, gridcolor="#e6eeed"))
    fig.update_layout(**kw)
    return fig


def _bubble(df, x, y, size, title, xt, yt, xline=None, yline=None):
    col = {"Visit now": CORAL, "Phone follow-up": GOLD, "Watch closely": "#3d5a80", "Routine": TEAL}
    f = go.Figure()
    for q, g in (df.groupby("quadrant") if "quadrant" in df else [("All", df)]):
        f.add_scatter(x=g[x], y=g[y], mode="markers+text", name=q, text=g["party"].str[:14], textposition="top center",
                      marker=dict(size=g[size].clip(lower=4), sizemode="area", sizeref=2 * max(df[size].max(), 1) / 40 ** 2, color=col.get(q, TEAL), opacity=.75, line=dict(width=1, color="#fff")),
                      hovertemplate="%{text}<br>" + xt + ": %{x:.0f}<br>" + yt + ": %{y:,.0f}<extra></extra>")
    if xline is not None:
        f.add_vline(x=xline, line_dash="dot", line_color="#7a8f8c")
    if yline is not None:
        f.add_hline(y=yline, line_dash="dot", line_color="#7a8f8c")
    return _lay(f, 360, xaxis_title=xt, yaxis_title=yt, title=dict(text=title, font=dict(size=14)))


def fig_bars(df, score, color, title):
    d = df.head(8).iloc[::-1]
    f = go.Figure(go.Bar(y=d["party"].str[:22], x=d[score], orientation="h", marker_color=color, text=[f"{v:.0f}" for v in d[score]], textposition="outside"))
    return _lay(f, 360, title=dict(text=title, font=dict(size=14)), xaxis_title="Priority score (0-100)", xaxis_range=[0, 115])


def build_visuals(res, prio, buffer):
    v = {}
    r = prio["ret"]
    if len(r):
        v["ar_bi"] = _bubble(r, "delay_days", "balance", "risk", "Receivables: who to chase", "Overdue / expected delay (days)", "Outstanding", 15, float(r["balance"].median()))
        v["ar_bar"] = fig_bars(r, "risk", CORAL, "Collection priority")
    s = prio["sup"]
    if len(s):
        v["ap_bi"] = _bubble(s.assign(party=s["party"]), "days_to_due", "balance", "urgency", "Payables: who to pay first", "Days to due (negative = overdue)", "Payable", 0, None)
        v["ap_bar"] = fig_bars(s, "urgency", GOLD, "Supplier payment priority")
    if res is None:
        return v
    x = [res["asof"]] + list(res["dates"])
    mk = lambda a: [res["opening"]] + list(a)
    f = go.Figure()
    f.add_scatter(x=x, y=mk(res["p90"]), line=dict(width=0), hoverinfo="skip", showlegend=False)
    f.add_scatter(x=x, y=mk(res["p10"]), line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,.16)", name="80% range (P10-P90)", hoverinfo="skip")
    f.add_scatter(x=x, y=mk(res["cash"]), mode="lines+markers", name="Projected cash", line=dict(color=TEAL, width=3), hovertemplate="%{x|%d %b}<br>Cash %{y:,.0f}<extra></extra>")
    f.add_hline(y=0, line_color="#7a8f8c", line_width=1)
    if buffer > 0:
        f.add_hline(y=buffer, line_color=CORAL, line_dash="dash", annotation_text="Minimum buffer", annotation_position="top left")
    m = res["prob"] >= 0.2
    if m.any():
        f.add_scatter(x=res["dates"][m], y=res["cash"][m], mode="markers", name="Shortage risk (20%+ chance)", customdata=res["prob"][m] * 100,
                      marker=dict(size=14, symbol="diamond", color=np.where(res["prob"][m] >= .5, CORAL, GOLD), line=dict(width=1, color="#fff")),
                      hovertemplate="%{x|%d %b}<br>Chance below buffer %{customdata:.0f}%<extra></extra>")
    v["forecast"] = _lay(f, 380, title=dict(text="13-week cash forecast", font=dict(size=14)))
    d = res["daily"].head(28)
    mon0 = d["Date"].iloc[0] - d["Date"].iloc[0].weekday() * DAY
    col, row = ((d["Date"] - mon0).dt.days // 7).to_numpy(), d["Date"].dt.weekday.to_numpy()
    z, t = np.full((7, col.max() + 1), np.nan), np.full((7, col.max() + 1), "", dtype=object)
    for c_, r_, dt_, n_ in zip(col, row, d["Date"], d["Net"]):
        z[r_, c_], t[r_, c_] = n_, f"{dt_:%a %d %b}<br>Net {n_:,.0f}"
    lim = float(np.nanmax(np.abs(z))) or 1.0
    h = go.Figure(go.Heatmap(z=z, text=t, hovertemplate="%{text}<extra></extra>", x=[f"Week of {mon0 + 7 * k * DAY:%d %b}" for k in range(z.shape[1])],
                             y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], zmin=-lim, zmax=lim, zmid=0, xgap=3, ygap=3,
                             colorscale=[[0, CORAL], [.5, "#f3efe6"], [1, TEAL]], colorbar=dict(thickness=10, len=.8)))
    v["heat"] = _lay(h, 300, title=dict(text="Next 28 days: daily net cash (green surplus, red deficit)", font=dict(size=14)), yaxis=dict(autorange="reversed"))
    lab = [f"{d:%d %b}" for d in res["dates"]]
    s_ = go.Figure([go.Bar(x=lab, y=res["a_in"], name="Scheduled / expected in", marker_color=TEAL), go.Bar(x=lab, y=-res["a_out"], name="Scheduled / expected out", marker_color=CORAL)])
    s_.add_scatter(x=lab, y=res["net"], name="Unified net forecast", mode="lines+markers", line=dict(color=INK, width=2))
    v["stress"] = _lay(s_, 340, barmode="relative", title=dict(text="Weekly inflow vs outflow stress", font=dict(size=14)))
    return v


# =====================================================================
# 5. AUTOMATIC EXECUTIVE SUMMARY (deterministic)
# =====================================================================
def render_auto_summary(cur, opening, months, gated, prio, res, buffer):
    e, L = html.escape, []
    L.append(f"Cash position: <b>{fm(opening, cur)}</b>. Data covers <b>{months:.1f} months</b> "
             + ("(below 6 months: forecasting is switched off)." if gated else "(forecasting enabled)."))
    r, s = prio["ret"], prio["sup"]
    if len(r):
        L.append("Collect first: " + "; ".join(f"<b>{e(x.party)}</b> ({fm(x.balance, cur)}, {x.delay_days:.0f} days late)" for x in r.head(3).itertuples()) + ".")
    if len(s):
        L.append("Pay first: " + "; ".join(f"<b>{e(x.party)}</b> ({fm(x.balance, cur)}, " + (f"{-x.days_to_due} days overdue" if x.days_to_due < 0 else f"due in {x.days_to_due} days") + ")"
                                            for x in s.head(3).itertuples()) + ".")
    if res is not None:
        k = int(np.argmin(res["cash"]))
        gap = max(0.0, buffer - float(res["cash"][k]))
        L.append(f"Lowest projected cash: <b>{fm(float(res['cash'][k]), cur)}</b> in the week ending <b>{res['dates'][k]:%d %b}</b>, "
                 f"with a <b>{100 * res['prob'][k]:.0f}%</b> chance of falling below your buffer" + (f"; expected gap <b>{fm(gap, cur)}</b>." if gap > 0 else "."))
        mt = res["metrics"]
        L.append("Walk-forward validation: " + (f"weekly MAE <b>{fm(mt['mae'], cur)}</b>, RMSE {fm(mt['rmse'], cur)}, sMAPE {mt['smape']:.0f}% over {mt['n']} out-of-fold forecasts ({mt['origins']} cut-offs)."
                                                if mt else "not enough history to validate yet."))
    return '<div class="sum"><b>Executive summary</b><ul>' + "".join(f"<li>{x}</li>" for x in L) + "</ul></div>"


# =====================================================================
# 6. DEMO DATA (goes through the same loader)
# =====================================================================
def make_demo(today):
    rng = np.random.default_rng(7)
    today = pd.Timestamp(today).normalize()
    start = today - 240 * DAY
    inv, rcp, bl, sp, ex = [], [], [], [], []
    for r in range(14):
        mu, terms = (2 if r < 5 else 10 if r < 10 else 30), (15 if r % 2 else 30)
        for wk in range(34):
            if rng.random() > .5:
                continue
            d = start + (7 * wk + int(rng.integers(0, 7))) * DAY
            if d > today:
                continue
            amt, due = float(round(rng.lognormal(np.log(400000), .4), -2)), d + terms * DAY
            inv.append((f"INV-{len(inv) + 1:04d}", f"Retailer {r + 1}", d, due, amt))
            pd_ = due + int(max(-3, rng.normal(mu, 4))) * DAY
            if pd_ <= today:
                rcp.append((f"RCP-{len(rcp) + 1:04d}", inv[-1][0], pd_, amt))
    for s in range(4):
        for k in range(24):
            d = start + int(10 * k + rng.integers(0, 6)) * DAY
            if d > today:
                continue
            amt, due = float(round(rng.uniform(600000, 1000000), -3)), d + 30 * DAY
            bl.append((f"BILL-{len(bl) + 1:04d}", f"Supplier {s + 1}", d, due, amt))
            if due + 3 * DAY <= today:
                sp.append((f"SPY-{len(sp) + 1:04d}", bl[-1][0], due + 3 * DAY, amt))
    for k in range(241):
        d = start + k * DAY
        for cond, cat, a in ((d.day == 1, "Salaries", 700000), (d.day == 5, "Rent", 250000), (d.weekday() == 0, "Transport", 140000)):
            if cond:
                ex.append((f"EXP-{len(ex) + 1:04d}", cat, d, a * float(rng.uniform(.95, 1.05))))
    mk = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    return {"sales": mk(inv, ["invoice_id", "retailer", "invoice_date", "due_date", "amount"]), "cust_pay": mk(rcp, ["payment_id", "invoice_id", "payment_date", "amount"]),
            "bills": mk(bl, ["bill_id", "supplier", "bill_date", "due_date", "amount"]), "sup_pay": mk(sp, ["payment_id", "bill_id", "payment_date", "amount"]),
            "expenses": mk(ex, ["expense_id", "category", "date", "amount"])}


# =====================================================================
# 7. APP
# =====================================================================
CSS = """<style>
.stApp{background:#eef3f2}.block-container{padding:2.4rem 1.2rem 1.5rem;max-width:1500px}
section[data-testid="stSidebar"]{background:#102a2e}section[data-testid="stSidebar"] :is(h1,h2,h3,label,p,span,small){color:#eef3f2!important}
.sum{background:#fff;border-left:6px solid #0f766e;border-radius:10px;padding:12px 18px;margin:6px 0 14px;color:#102a2e}.sum ul{margin:6px 0 0 18px;padding:0}.sum li{margin:3px 0}
div[data-testid="stPlotlyChart"]{background:#fff;border-radius:10px;padding:4px}
button[data-baseweb="tab"][aria-selected="true"] p{color:#0f766e;font-weight:700}
</style>"""


def _read(f):
    return pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)


def main():
    st.set_page_config(page_title="CashFlow AI", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    sb = st.sidebar
    sb.header("CashFlow AI")
    biz, cur = sb.text_input("Business name", "My Distributor"), sb.text_input("Currency", "PKR")
    opening = sb.number_input("Cash balance on the as-of date", value=0.0, step=100000.0, format="%.0f")
    buffer = sb.number_input("Minimum cash buffer", value=0.0, min_value=0.0, step=100000.0, format="%.0f")
    raw = {}
    for k, (label, _, _) in SCHEMA.items():
        f = sb.file_uploader(label, type=["csv", "xlsx"], key=f"up_{k}")
        if f is not None:
            try:
                raw[k] = _read(f)
            except Exception as ex:
                sb.error(f"{label}: could not be read ({ex})")
    if sb.button("Load demo data"):
        st.session_state["demo"] = make_demo(date.today())
    if sb.button("Clear demo data"):
        st.session_state.pop("demo", None)
    if not raw and "demo" in st.session_state:
        raw = st.session_state["demo"]
        st.warning("DEMO DATA: synthetic and fictional.")
    st.title(f"{biz}: cash flow and working capital")
    if not raw:
        st.info("Upload your sales invoices, customer payments, supplier bills, supplier payments and expenses in the sidebar (CSV or Excel), or load the demo data.")
        st.stop()
    data, issues = load_and_validate_data(raw)
    with sb.expander("Data checks", expanded=any(lv == "error" for lv, _ in issues)):
        for lv, tx in issues:
            {"error": st.error, "warning": st.warning, "info": st.info}[lv](tx)
        st.caption(" | ".join(f"{SCHEMA[k][0]}: {len(data[k]):,}" for k in data))
    mn, mx = date_bounds(data)
    if mn is None or not len(data["sales"]) + len(data["bills"]):
        st.error("No usable invoices or bills were found. Check the column names in the Data checks box.")
        st.stop()
    asof = pd.Timestamp(sb.date_input("As-of date", value=mx.date(), min_value=mn.date(), key=f"asof_{mx.date()}")).normalize()
    months = span_months(data, asof)
    gated = months < MIN_MONTHS
    prio = compute_party_priorities(data, asof)
    res = None
    if gated:
        st.warning(GATE_MSG)
        st.toast(GATE_MSG)
    else:
        try:
            res = run_unified_engine(data, asof, opening, buffer)
        except Exception as ex:
            st.error(f"The forecast could not be built: {ex}")
    st.markdown(render_auto_summary(cur, opening, months, gated, prio, res, buffer), unsafe_allow_html=True)
    vis = build_visuals(res, prio, buffer)
    names = (["Cash forecast"] if res is not None else []) + ["Collections", "Payments"]
    tabs = dict(zip(names, st.tabs(names)))
    if res is not None:
        with tabs["Cash forecast"]:
            st.plotly_chart(vis["forecast"], use_container_width=True, key="v_fc")
            a, b = st.columns([1, 1])
            a.plotly_chart(vis["heat"], use_container_width=True, key="v_heat")
            b.plotly_chart(vis["stress"], use_container_width=True, key="v_stress")
            w, mt = res["weights"], res["metrics"]
            st.caption("One engine feeds every chart: ledger by due date and party delay quantiles (A), gradient boosting on weekly cash changes (B), SARIMAX / calendar cycle (C)"
                       + (" [SARIMAX did not converge: calendar fallback used]" if not res["sarimax_ok"] else "")
                       + f". Blend weights from walk-forward error: " + (", ".join(f"{k} {100 * v / sum(w.values()):.0f}%" for k, v in w.items()) if w else "equal")
                       + ". Bands and shortage chances come from out-of-fold residuals" + (f" ({mt['n']} forecasts)." if mt else ", which are not available yet."))
            with st.expander("Validation detail and weekly numbers"):
                if mt:
                    st.write({k: round(v, 1) for k, v in mt["by_comp"].items()} | {"Blend MAE": round(mt["mae"], 1)})
                st.dataframe(pd.DataFrame({"Week ending": res["dates"].strftime("%d %b %Y"), "Net": res["net"].round(0), "Cash": res["cash"].round(0), "P10": res["p10"].round(0),
                                           "P90": res["p90"].round(0), "Chance below buffer %": (100 * res["prob"]).round(0)}), hide_index=True)
    with tabs["Collections"]:
        if "ar_bi" in vis:
            a, b = st.columns([3, 2])
            a.plotly_chart(vis["ar_bi"], use_container_width=True, key="v_arbi")
            b.plotly_chart(vis["ar_bar"], use_container_width=True, key="v_arbar")
            with st.expander("Retailer details"):
                st.dataframe(prio["ret"][["party", "balance", "overdue_days", "exp_delay", "iqr", "risk", "quadrant"]].round(0), hide_index=True)
        else:
            st.success("No open customer invoices.")
    with tabs["Payments"]:
        if "ap_bi" in vis:
            a, b = st.columns([3, 2])
            a.plotly_chart(vis["ap_bi"], use_container_width=True, key="v_apbi")
            b.plotly_chart(vis["ap_bar"], use_container_width=True, key="v_apbar")
            with st.expander("Supplier details"):
                st.dataframe(prio["sup"].round(0), hide_index=True)
        else:
            st.success("No open supplier bills.")
    st.caption("Estimates from your own data, not guarantees. This tool never makes payments.")


main()
