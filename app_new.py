"""
CashFlow AI  (hackathon MVP, single file)

Know when your money will arrive, when your payments are due,
and when your business may run short of cash.

HOW THE FILE IS ORGANISED
  1. Constants & settings          (change the Groq model name here)
  2. Data validation               (clean_table, cross_checks)
  3. Calculation functions         (deterministic: Pandas/NumPy only, NO AI)
  4. Scenarios, daily view, shortages (all built on the ONE ML forecast)
  5. Synthetic sample data
  6. AI helpers (Groq)             (the AI only explains numbers calculated above)
  7. Excel report
  8. Streamlit user interface
  9. ML forecast engine (stacked ML ensemble), macro signals, dashboard
 10. Combined-file normaliser
"""
import html as htmllib
import difflib
import io
import json
import unicodedata
import warnings
import zipfile
import math
import urllib.parse
import re
import xml.etree.ElementTree as ET
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st
import streamlit.components.v1 as components

# =====================================================================
# 1. CONSTANTS & SETTINGS
# =====================================================================
GROQ_MODEL = "openai/gpt-oss-120b"   # <- if Groq renames the model, change it here only

HORIZON_WEEKS = 13          # forecast length
DAILY_DAYS = 28             # day-by-day view covers the first 4 weeks
OPEN_TOL = 1.0              # balances of 1 currency unit or less count as fully paid
HIGH_DELAY, MED_DELAY = 20, 7          # average delay (days) thresholds for risk
HIGH_LATE, MED_LATE = 0.60, 0.30       # late-payment-rate thresholds for risk
BUCKETS = ["Not yet due", "1-30 days", "31-60 days", "61-90 days", "90+ days"]

DISCLAIMER = ("Accuracy is measured by back-testing the model on your own history (see the Forecast tab). "
              "Treat the forecast as a decision-support estimate, not a guarantee.")

# Required columns for each of the five datasets
SCHEMAS = {
    "sales": dict(label="Sales invoices", id="invoice_id",
                  cols=["invoice_id", "retailer", "invoice_date", "due_date", "amount"],
                  dates=["invoice_date", "due_date"]),
    "cust_pay": dict(label="Customer payments", id="payment_id",
                     cols=["payment_id", "invoice_id", "retailer", "payment_date", "amount"],
                     dates=["payment_date"]),
    "bills": dict(label="Supplier bills", id="bill_id",
                  cols=["bill_id", "supplier", "bill_date", "due_date", "amount"],
                  dates=["bill_date", "due_date"]),
    "sup_pay": dict(label="Supplier payments", id="payment_id",
                    cols=["payment_id", "bill_id", "supplier", "payment_date", "amount"],
                    dates=["payment_date"]),
    "expenses": dict(label="Operating expenses", id="expense_id",
                     cols=["expense_id", "category", "date", "amount"],
                     dates=["date"]),
}

# What-if scenarios: only the changed settings are listed


# =====================================================================
# 2. DATA VALIDATION
# =====================================================================
def clean_table(key, raw):
    """Validate one uploaded table. Returns (clean_dataframe_or_None, [(level, message), ...])."""
    sch, msgs = SCHEMAS[key], []
    label = sch["label"]
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # 1) mandatory columns
    missing = [c for c in sch["cols"] if c not in df.columns]
    if missing:
        return None, [("error", f"{label}: missing required column(s): {', '.join(missing)}. "
                                f"Please add them and upload again.")]
    df = df[sch["cols"]].dropna(how="all").copy()

    # tidy text columns
    for c in [c for c in sch["cols"] if c not in sch["dates"] + ["amount"]]:
        df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaT": np.nan})

    def drop(mask, why):
        nonlocal df
        n = int(mask.sum())
        if n:
            msgs.append(("warning", f"{label}: {n} row(s) removed {why}."))
            df = df[~mask].copy()

    # 2) missing values
    drop(df.isna().any(axis=1), "because a mandatory value is missing")
    # 3) invalid dates
    for c in sch["dates"]:
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.normalize()
    drop(df[sch["dates"]].isna().any(axis=1), "because a date is invalid (please use YYYY-MM-DD)")
    # 4) invalid amounts
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    drop(df["amount"].isna() | (df["amount"] <= 0), "because the amount is not a positive number")
    # 5) duplicate IDs
    drop(df.duplicated(subset=[sch["id"]], keep="first"),
         f"because {sch['id']} is duplicated (first occurrence kept)")
    # 6) due date before document date (kept, but flagged)
    if "due_date" in sch["dates"]:
        first_date = sch["dates"][0]
        n = int((df["due_date"] < df[first_date]).sum())
        if n:
            msgs.append(("warning", f"{label}: {n} row(s) have a due date earlier than the document date. "
                                    f"They are kept, but please check them."))
    df = df.reset_index(drop=True)
    msgs.append(("success", f"{label}: {len(df):,} valid rows loaded."))
    return df, msgs


def cross_checks(data):
    """Checks that need more than one table (unmatched payments)."""
    msgs = []
    pairs = [("cust_pay", "sales", "invoice_id", "customer payment(s)", "invoice"),
             ("sup_pay", "bills", "bill_id", "supplier payment(s)", "bill")]
    for pay_key, doc_key, col, name, doc_name in pairs:
        if pay_key in data and doc_key in data:
            un = data[pay_key][~data[pay_key][col].isin(data[doc_key][col])]
            if len(un):
                msgs.append(("warning", f"{len(un)} {name} worth {un['amount'].sum():,.0f} do not match any {doc_name} "
                                        f"({col} not found). They are EXCLUDED from the calculations."))
    return msgs


# =====================================================================
# 3. CALCULATIONS (deterministic, no AI)
# =====================================================================
def doc_status(docs, pays, asof):
    """
    Works for both invoices and supplier bills.
    docs: doc_id, party, doc_date, due_date, amount     pays: doc_id, payment_date, amount
    Adds paid, balance (partial payments handled), settled_date, ageing bucket etc.
    """
    d = docs[docs["doc_date"] <= asof].copy()
    p = pays[(pays["payment_date"] <= asof) & pays["doc_id"].isin(d["doc_id"])].sort_values("payment_date").copy()
    d["paid"] = d["doc_id"].map(p.groupby("doc_id")["amount"].sum()).fillna(0.0)
    raw_bal = d["amount"] - d["paid"]
    d["overpaid"] = (-raw_bal).clip(lower=0).round(2)
    d["balance"] = raw_bal.clip(lower=0).round(2)
    # date on which cumulative payments first covered the full amount
    p["cum"] = p.groupby("doc_id")["amount"].cumsum()
    p = p.merge(d[["doc_id", "amount"]].rename(columns={"amount": "doc_amt"}), on="doc_id")
    done = p[p["cum"] >= p["doc_amt"] - OPEN_TOL].groupby("doc_id")["payment_date"].min()
    d["settled_date"] = pd.to_datetime(d["doc_id"].map(done.to_dict()), errors="coerce")
    d["is_open"] = d["balance"] > OPEN_TOL
    d["is_cash"] = d["due_date"] <= d["doc_date"]          # cash sale: due the same day
    d["days_overdue"] = (asof - d["due_date"]).dt.days.clip(lower=0).where(d["is_open"], 0).astype(int)
    d["bucket"] = pd.cut(d["days_overdue"], bins=[-1, 0, 30, 60, 90, 100000], labels=BUCKETS)
    return d










# =====================================================================
# 4. XGBOOST FORECAST ENGINE (machine learning only, no rule-based forecasting)
# =====================================================================
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
from sklearn.ensemble import HistGradientBoostingRegressor

H_DAYS = HORIZON_WEEKS * 7
Z80 = 1.2816


def prepare(data, as_of):
    """Position of today: balances, ageing and open documents (facts, not forecasts)."""
    asof = pd.Timestamp(as_of).normalize()
    sales = data["sales"].rename(columns={"invoice_id": "doc_id", "retailer": "party", "invoice_date": "doc_date"})
    cpay = data["cust_pay"].rename(columns={"invoice_id": "doc_id", "retailer": "party"})
    bl = data["bills"].rename(columns={"bill_id": "doc_id", "supplier": "party", "bill_date": "doc_date"})
    spay = data["sup_pay"].rename(columns={"bill_id": "doc_id", "supplier": "party"})
    ignored = int((data["sales"]["invoice_date"] > asof).sum() + (data["cust_pay"]["payment_date"] > asof).sum()
                  + (data["bills"]["bill_date"] > asof).sum() + (data["sup_pay"]["payment_date"] > asof).sum()
                  + (data["expenses"]["date"] > asof).sum())
    inv, bills = doc_status(sales, cpay, asof), doc_status(bl, spay, asof)

    def balances(df, party_name, doc_name):
        t = df.groupby("party").agg(a=("amount", "sum"), b=("paid", "sum"), c=("balance", "sum"),
                                    d=("is_open", "sum")).reset_index()
        t.columns = [party_name, f"{doc_name} total", "Paid", "Outstanding", f"Open {doc_name.lower()}s"]
        t["Overdue"] = t[party_name].map(df[df["days_overdue"] > 0].groupby("party")["balance"].sum()).fillna(0.0)
        return t.sort_values("Outstanding", ascending=False).reset_index(drop=True)

    def totals(df):
        out = float(df["balance"].sum())
        over = float(df.loc[df["days_overdue"] > 0, "balance"].sum())
        return dict(total=float(df["amount"].sum()), paid=float(df["paid"].sum()), overpaid=float(df["overpaid"].sum()),
                    outstanding=out, overdue=over, current=out - over)
    return dict(asof=asof, inv=inv, bills=bills, open_inv=inv[inv["is_open"]].copy(), open_bills=bills[bills["is_open"]].copy(),
                rec=totals(inv), pay=totals(bills), ignored=ignored,
                ret_bal=balances(inv, "Retailer", "Invoiced").rename(columns={"Invoiced total": "Invoiced"}),
                sup_bal=balances(bills, "Supplier", "Billed").rename(columns={"Billed total": "Billed"}))


def inv_view(o):
    d = o[["doc_id", "party", "doc_date", "due_date", "amount", "paid", "balance", "days_overdue"]].copy()
    d.columns = ["Invoice", "Retailer", "Invoice date", "Due date", "Invoice amount", "Paid so far", "Balance", "Days overdue"]
    return d


def bill_view(o):
    d = o[["doc_id", "party", "doc_date", "due_date", "amount", "paid", "balance", "days_overdue"]].copy()
    d.columns = ["Bill", "Supplier", "Bill date", "Due date", "Bill amount", "Paid so far", "Balance", "Days overdue"]
    return d


def _ledger(data, cut):
    """Everything that was known on `cut`: daily cash series plus invoices/bills with their payments."""
    k = lambda key, col: data[key][data[key][col] <= cut]
    s, cp, b, sp, ex = k("sales", "invoice_date"), k("cust_pay", "payment_date"), k("bills", "bill_date"), k("sup_pay", "payment_date"), k("expenses", "date")
    start = min(x.min() for x in (s["invoice_date"], b["bill_date"], cp["payment_date"], sp["payment_date"], ex["date"]) if len(x))
    idx = pd.date_range(start, cut)
    day = lambda df, col: df.groupby(col)["amount"].sum().reindex(idx, fill_value=0.0)
    docs = lambda df, key, dcol: df.rename(columns={key: "id", dcol: "date", "due_date": "due"})[["id", "date", "due", "amount"]]
    pays = lambda df, key: df.rename(columns={key: "id", "payment_date": "date"})[["id", "date", "amount"]]
    return dict(start=start, s_in=day(cp, "payment_date"), s_ex=day(ex, "date"), s_out=day(sp, "payment_date") + day(ex, "date"),
                sales_d=day(s, "invoice_date"), bills_d=day(b, "bill_date"),
                ar=(docs(s, "invoice_id", "invoice_date"), pays(cp, "invoice_id")), ap=(docs(b, "bill_id", "bill_date"), pays(sp, "bill_id")))


def _block(L, o, n):
    """Features for forecasting each of the n days after origin `o`, using only information known at `o`."""
    days = pd.date_range(o + pd.Timedelta(days=1), periods=n)
    F = pd.DataFrame({"h": np.arange(1, n + 1), "dow": days.dayofweek, "dom": days.day,
                      "month_end": ((days.day >= 26) | (days.day <= 2)).astype(int)})
    for nm, (docs, pays) in (("ar", L["ar"]), ("ap", L["ap"])):
        d = docs[docs["date"] <= o]
        paid = pays[pays["date"] <= o].groupby("id")["amount"].sum()
        d = d.assign(bal=d["amount"] - d["id"].map(paid).fillna(0.0))
        d = d[d["bal"] > OPEN_TOL]
        by = d.groupby("due")["bal"].sum().reindex(days, fill_value=0.0)
        F[f"{nm}_due_day"], F[f"{nm}_due_wk"] = by.to_numpy(), by.rolling(7, center=True, min_periods=1).sum().to_numpy()
        F[f"{nm}_open"], F[f"{nm}_late"] = float(d["bal"].sum()), float(d.loc[d["due"] <= o, "bal"].sum())
    for nm, key in (("in", "s_in"), ("out", "s_out"), ("sales", "sales_d"), ("bills", "bills_d")):
        ser = L[key].loc[:o]
        for w in (7, 28, 84):
            F[f"{nm}_{w}"] = float(ser.iloc[-w:].sum())
    ex = L["s_ex"].loc[:o]
    F["exp_dom"] = F["dom"].map(ex.groupby(ex.index.day).mean()).fillna(0.0).to_numpy()
    si = L["s_in"].loc[:o]
    F["in_dow"] = F["dow"].map(si.groupby(si.index.dayofweek).mean()).fillna(0.0).to_numpy()
    return F


def _new_model():
    if XGBRegressor is not None:
        return "XGBoost", XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.3, n_estimators=300, max_depth=4,
                                       learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                                       reg_lambda=2.0, random_state=42, n_jobs=2)
    return "Gradient boosting", HistGradientBoostingRegressor(loss="poisson", max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)




def _predict(fit, L, cut, n):
    F = _block(L, cut, n)
    return tuple(np.clip(fit[k][0].predict(F) * fit[k][1], 0, None) for k in ("in", "out"))










GROUPS = {"Invoices and bills falling due": ["ar_due_day", "ar_due_wk", "ap_due_day", "ap_due_wk"],
          "Open and late balances": ["ar_open", "ar_late", "ap_open", "ap_late"],
          "Recent cash and sales trend": [f"{a}_{w}" for a in ("in", "out", "sales", "bills") for w in (7, 28, 84)],
          "Weekday and month-end pattern": ["dow", "dom", "month_end", "in_dow"],
          "Regular monthly costs (salary, rent)": ["exp_dom"]}
ERP_PRESETS = {
    "Tally Prime / ERP 9": dict(cols={"date": "date", "particulars": "party", "voucher_type": "type", "vch_type": "type", "voucher_no": "id",
                                      "vch_no": "id", "ref_no": "ref", "due_date": "due", "due_on": "due"},
                                amt=["debit_amount", "debit", "credit_amount", "credit", "amount"],
                                types=[("sales", "sales invoice"), ("receipt", "customer receipt"), ("purchase", "supplier bill"), ("payment", "supplier payment")]),
    "QuickBooks": dict(cols={"date": "date", "transaction_type": "type", "type": "type", "num": "id", "name": "party", "due_date": "due", "amount": "amount"},
                       amt=["amount"], types=[("bill payment", "supplier payment"), ("bill", "supplier bill"), ("invoice", "sales invoice"), ("sales receipt", "sales invoice"),
                                              ("payment", "customer receipt"), ("expense", "expense"), ("check", "expense"), ("cheque", "expense")]),
    "Odoo": dict(cols={"number": "id", "partner": "party", "customer_vendor": "party", "invoice_bill_date": "date", "date": "date", "due_date": "due",
                       "invoice_date_due": "due", "type": "type", "move_type": "type"}, amt=["total", "amount_total", "amount"],
                 types=[("customer invoice", "sales invoice"), ("out_invoice", "sales invoice"), ("vendor bill", "supplier bill"), ("in_invoice", "supplier bill"),
                        ("vendor payment", "supplier payment"), ("send", "supplier payment"), ("customer payment", "customer receipt"), ("receive", "customer receipt")]),
    "Other ERP or Excel export (auto-detect)": None}


def erp_prepare(files, erp):
    """Reads one or more ERP exports and renames their columns/voucher types to the app's own ledger format."""
    frames = [pd.read_csv(f, dtype=str, keep_default_na=False) if f.name.lower().endswith(".csv") else pd.read_excel(f, dtype=object) for f in files]
    raw, p = pd.concat(frames, ignore_index=True), ERP_PRESETS[erp]
    if p is None:
        return raw
    raw.columns = [_hnorm(c) for c in raw.columns]
    out = pd.DataFrame(index=raw.index)
    for src, dst in p["cols"].items():
        if src in raw.columns and dst not in out.columns:
            out[dst] = raw[src]
    amt = None
    for c in p["amt"]:
        if c in raw.columns:
            v = to_amount(raw[c]).abs().replace(0, np.nan)
            amt = v if amt is None else amt.fillna(v)
    if amt is not None:
        out["amount"] = amt
    if "type" in out:
        out["type"] = out["type"].map(lambda v: next((c for k, c in p["types"] if k in str(v).lower()), np.nan))
    return out


def empty_known():
    return pd.DataFrame({"Date": pd.Series(dtype="datetime64[ns]"), "Description": pd.Series(dtype="object"),
                         "Type": pd.Series(dtype="object"), "Amount": pd.Series(dtype="float64")})


def _fit(L, cut):
    """Direct multi-horizon model (horizon is a feature): one model for money in, one for money out."""
    X, Yi, Yo = [], [], []
    for o in pd.date_range(L["start"] + pd.Timedelta(days=28), cut - pd.Timedelta(days=1), freq="2D"):
        days = pd.date_range(o + pd.Timedelta(days=1), periods=H_DAYS)
        ok = (days <= cut)
        X.append(_block(L, o, H_DAYS)[ok])
        Yi.append(L["s_in"].reindex(days[ok]).to_numpy())
        Yo.append(L["s_out"].reindex(days[ok]).to_numpy())
    if not X or sum(map(len, X)) < 300:
        return None
    X = pd.concat(X, ignore_index=True)
    fit = {"med": X.median()}
    for key, Y in (("in", np.concatenate(Yi)), ("out", np.concatenate(Yo))):
        name, mdl = _new_model()
        sc = max(float(Y.mean()), 1.0)
        mdl.fit(X, Y / sc)
        fit[key] = (mdl, sc)
    fit["name"] = name
    return fit


def _backtest(data, asof):
    """Walk-forward test at 28, 56 and 84 days ago; also scores the simple 'last 4 weeks average' for comparison."""
    full, rows = _ledger(data, asof), []
    for k in (1, 2, 3):
        cut = asof - pd.Timedelta(days=28 * k)
        L = _ledger(data, cut)
        fit = _fit(L, cut)
        if fit is None:
            continue
        pi, po = _predict(fit, L, cut, 28)
        ni, no = float(L["s_in"].iloc[-28:].sum()) / 4, float(L["s_out"].iloc[-28:].sum()) / 4
        days = pd.date_range(cut + pd.Timedelta(days=1), periods=28)
        ai, ao = full["s_in"].reindex(days).to_numpy(), full["s_out"].reindex(days).to_numpy()
        for w in range(4):
            sl = slice(7 * w, 7 * w + 7)
            rows.append(dict(Cut=cut, Week=w + 1, pred_in=pi[sl].sum(), act_in=ai[sl].sum(), pred_out=po[sl].sum(), act_out=ao[sl].sum(),
                             naive_in=ni, naive_out=no))
    return pd.DataFrame(rows, columns=["Cut", "Week", "pred_in", "act_in", "pred_out", "act_out", "naive_in", "naive_out"])


def _explain(fit, L, asof):
    """Approximate drivers: how much each group of facts moves the forecast versus a typical period."""
    F, rows = _block(L, asof, H_DAYS), []
    for key, label in (("in", "Money in"), ("out", "Money out")):
        mdl, sc = fit[key]
        base = np.clip(mdl.predict(F) * sc, 0, None)
        for g, cols in GROUPS.items():
            G = F.copy()
            for c in cols:
                G[c] = fit["med"][c]
            eff = base - np.clip(mdl.predict(G) * sc, 0, None)
            rows += [dict(Week=w + 1, Flow=label, Driver=g, Effect=float(eff[7 * w:7 * w + 7].sum())) for w in range(HORIZON_WEEKS)]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Training XGBoost on your history and back-testing it...")
def ml_flows(data, as_of):
    asof = pd.Timestamp(as_of).normalize()
    L = _ledger(data, asof)
    fit = _fit(L, asof)
    if fit is None:
        return None
    pi, po = _predict(fit, L, asof, H_DAYS)
    return dict(name=fit["name"], pi=pi, po=po, detail=_backtest(data, asof), explain=_explain(fit, L, asof), hist_days=int((asof - L["start"]).days))


def _acc(d, a="pred"):
    miss = (d[f"{a}_in"] - d["act_in"]).abs().sum() + (d[f"{a}_out"] - d["act_out"]).abs().sum()
    return max(0.0, 100 * (1 - miss / max((d["act_in"] + d["act_out"]).sum(), 1.0)))


def ml_engine(data, as_of, opening, threshold, known=None):
    """13-week and 28-day cash views = model forecast + the one-off items the user entered."""
    r = ml_flows(data, as_of)
    if r is None:
        raise ValueError("The model needs at least about 8 weeks of history to train.")
    asof, det = pd.Timestamp(as_of).normalize(), r["detail"]
    ki, ko = np.zeros(H_DAYS), np.zeros(H_DAYS)
    kn = (known if known is not None else empty_known()).copy()
    kn["Amount"] = pd.to_numeric(kn["Amount"], errors="coerce")
    kn = kn.dropna(subset=["Date", "Amount"])
    for x in kn.itertuples():
        i = (pd.Timestamp(x.Date).normalize() - asof).days - 1
        if 0 <= i < H_DAYS and x.Amount > 0:
            (ki if x.Type == "Money in" else ko)[i] += float(x.Amount)
    pi, po = r["pi"] + ki, r["po"] + ko
    tbl = pd.DataFrame([dict(Model=f"Week {w} ahead", **{"Accuracy %": _acc(g), "Simple average %": _acc(g, "naive"),
                        "Inflow error %": 100 * (g["pred_in"] - g["act_in"]).abs().sum() / max(g["act_in"].sum(), 1.0),
                        "Outflow error %": 100 * (g["pred_out"] - g["act_out"]).abs().sum() / max(g["act_out"].sum(), 1.0)})
                        for w, g in det.groupby("Week")], columns=["Model", "Accuracy %", "Simple average %", "Inflow error %", "Outflow error %"])
    acc, naive = (_acc(det), _acc(det, "naive")) if len(det) else (None, None)
    err = (det["pred_in"] - det["pred_out"]) - (det["act_in"] - det["act_out"])
    sd = float(np.sqrt(np.mean(err ** 2))) if len(det) else 0.15 * float(po.sum() / HORIZON_WEEKS)
    cov = None
    if det["Cut"].nunique() >= 2:                       # range check: band from the other folds, tested on the held-out fold
        hit = []
        for cut, g in det.groupby("Cut"):
            s_o = np.sqrt((err[det["Cut"] != cut] ** 2).mean())
            hit += list(err[g.index].abs() <= Z80 * s_o)
        cov = 100 * float(np.mean(hit))
    wi, wo = pi.reshape(HORIZON_WEEKS, 7).sum(1), po.reshape(HORIZON_WEEKS, 7).sum(1)
    close, wk = float(opening) + np.cumsum(wi - wo), np.arange(1, HORIZON_WEEKS + 1)
    band = Z80 * sd * np.sqrt(wk)
    chance = lambda c, s_: 100 * 0.5 * (1 + np.vectorize(math.erf)((threshold - c) / (np.maximum(s_, 1.0) * math.sqrt(2))))
    start, labels = [asof + pd.Timedelta(days=1 + 7 * i) for i in range(HORIZON_WEEKS)], [f"W{i}" for i in wk]
    fc = pd.DataFrame({"Week": labels, "Week start": start, "Total inflows": wi, "Total outflows": wo, "Net cash flow": wi - wo,
                       "Known items (net)": ki.reshape(HORIZON_WEEKS, 7).sum(1) - ko.reshape(HORIZON_WEEKS, 7).sum(1),
                       "Closing cash": close, "Shortage?": close < threshold})
    path = pd.DataFrame({"Week": labels, "Inflow": wi, "Outflow": wo, "Net": wi - wo, "Closing": close,
                         "P10": close - band, "P90": close + band, "Chance": chance(close, sd * np.sqrt(wk))})
    n = DAILY_DAYS
    dcl, dsd = float(opening) + np.cumsum(pi[:n] - po[:n]), sd / math.sqrt(7) * np.sqrt(np.arange(1, n + 1))
    dd = pd.DataFrame({"Date": [asof + pd.Timedelta(days=i) for i in range(1, n + 1)], "Inflows": pi[:n], "Outflows": po[:n], "Net": pi[:n] - po[:n],
                       "Closing cash": dcl, "P10": dcl - Z80 * dsd, "P90": dcl + Z80 * dsd, "Chance %": chance(dcl, dsd)})
    return dict(best=r["name"], acc=acc, naive_acc=naive, coverage=cov, tbl=tbl, path=path, fc=fc, dd=dd, detail=det, sd=sd,
                assumed=not len(det), weights=None, explain=r["explain"], hist_days=r["hist_days"])


def trust_level(ml):
    """Plain-language rating from how much data there is and how the model did in back-tests."""
    pts, why = 0, []
    d, acc, nv, cov = ml["hist_days"], ml["acc"], ml["naive_acc"], ml["coverage"]
    if d >= 365:
        pts += 1
        why.append(f"Good: {d} days of history.")
    else:
        why.append(f"Limited history: {d} days. A year or more is better because festivals and seasons repeat yearly.")
    if acc is None:
        why.append("Accuracy could not be tested because there is too little history.")
    else:
        if acc >= nv + 5:
            pts += 1
            why.append(f"Good: better than the simple 'last 4 weeks average' ({acc:.0f}% vs {nv:.0f}%).")
        else:
            why.append(f"Not clearly better than the simple 'last 4 weeks average' ({acc:.0f}% vs {nv:.0f}%).")
        if acc >= 70:
            pts += 1
            why.append(f"Good: back-tested accuracy is {acc:.0f}%.")
        else:
            why.append(f"Back-tested accuracy is only {acc:.0f}%.")
    if cov is not None:
        why.append(f"Range check: in tests the 80% range held {cov:.0f}% of the time (based on only {len(ml['detail'])} test weeks).")
    return ("High" if pts >= 3 else "Medium" if pts == 2 else "Low"), why


def plan_actions(m, fc, path, threshold, cur):
    """Turns the forecast into steps: money to arrange, bills to delay, retailers to chase (planning arithmetic on your own open items)."""
    asof, close, short = m["asof"], fc["Closing cash"].to_numpy(), fc["Shortage?"].to_numpy()
    need, safe = max(0.0, threshold - float(close.min())), max(0.0, threshold - float(path["P10"].min()))
    first = fc.loc[int(short.argmax()), "Week start"] if short.any() else None
    inv = m["inv"]
    od = inv[inv["is_open"] & (inv["days_overdue"] > 0)]
    hist = inv[inv["settled_date"].notna() & ~inv["is_cash"]].assign(late=lambda d: (d["settled_date"] - d["due_date"]).dt.days)
    coll = (od.groupby("party").agg(Overdue=("balance", "sum"), Invoices=("doc_id", "count"), Oldest=("days_overdue", "max")).reset_index()
            .rename(columns={"party": "Retailer", "Oldest": "Oldest (days late)"}))
    coll["Usually pays (days late)"] = coll["Retailer"].map(hist.groupby("party")["late"].mean()).round(0)
    coll = coll.sort_values("Overdue", ascending=False).reset_index(drop=True)
    coll["Cash if collected (running total)"] = coll["Overdue"].cumsum()
    coll["Shortfall covered %"] = (100 * coll["Cash if collected (running total)"] / need).clip(upper=100) if need > 0 else np.nan
    cols = ["Supplier", "Bill", "Due date", "Amount", "Delay payment by (days)", "New payment date"]
    rows, left, recovers = [], need, True
    if need > 0:
        i0 = int(short.argmax())
        end = fc.loc[i0, "Week start"] + pd.Timedelta(days=6)
        rec = next((j for j in range(i0 + 1, len(fc)) if not short[j]), None)
        recovers = rec is not None
        target = fc.loc[rec, "Week start"] if recovers else end + pd.Timedelta(days=14)
        ob = m["open_bills"]
        for b in ob[ob["due_date"] <= end].sort_values("balance", ascending=False).itertuples():
            if left <= 0:
                break
            start = max(b.due_date, asof)
            days = int(np.clip((target - start).days, 1, 45))
            rows.append({"Supplier": b.party, "Bill": b.doc_id, "Due date": b.due_date, "Amount": b.balance,
                         "Delay payment by (days)": days, "New payment date": start + pd.Timedelta(days=days)})
            left -= b.balance
    defer = pd.DataFrame(rows, columns=cols)
    text = ("[Action plan] " + (f"Arrange at least {need:,.0f} {cur} by the week starting {first:%d %b %Y} (bad case {safe:,.0f}). "
            f"Delaying {len(defer)} bill(s) would free {need - max(left, 0):,.0f}. " if need > 0 else "No funding gap in the 13-week forecast. ")
            + "Top overdue retailers: " + "; ".join(f"{x.Retailer} {x.Overdue:,.0f}" for x in coll.head(5).itertuples()))
    return dict(need=need, safe=safe, first=first, collect=coll, defer=defer, covered=need - max(left, 0.0), recovers=recovers, text=text)


@st.cache_data(show_spinner=False)
def _ai_msg(system, prompt, key):
    return ask_groq(system, [{"role": "user", "content": prompt}], key, max_tokens=400)


def reminder_text(m, party, lang, tone, cur, biz, key=None):
    """Payment reminder for one retailer, using only that retailer's real overdue invoices."""
    inv = m["inv"]
    od = inv[(inv["party"] == party) & inv["is_open"] & (inv["days_overdue"] > 0)].sort_values("due_date")
    tot = float(od["balance"].sum())
    lines = "\n".join(f"- {x.doc_id}: {cur} {x.balance:,.0f} (due {x.due_date:%d %b %Y})" for x in od.head(8).itertuples())
    T = {"Roman Urdu": ("Assalam o Alaikum {p} sahib,\n{b} ki taraf se yaad dehani: neeche diye gaye invoices ki adaigi ka waqt guzar chuka hai:\n{l}\nKul raqam: {c} {t}.\n",
                        "Barae meherbani is hafte tak adaigi kar dein ya adaigi ki tareekh bata dein. Shukriya.",
                        "Barae meherbani aaj ya kal tak adaigi kar dein, warna aage ka maal rokna pare ga. Agar adaigi ho chuki hai to raseed bhej dein."),
         "Urdu": ("السلام علیکم {p} صاحب،\n{b} کی طرف سے یاد دہانی: درج ذیل انوائسز کی ادائیگی کا وقت گزر چکا ہے:\n{l}\nکل رقم: {c} {t}۔\n",
                  "برائے مہربانی اس ہفتے تک ادائیگی کر دیں یا ادائیگی کی تاریخ بتا دیں۔ شکریہ۔",
                  "برائے مہربانی آج یا کل تک ادائیگی کر دیں، ورنہ آئندہ مال روکنا پڑے گا۔ اگر ادائیگی ہو چکی ہے تو رسید بھیج دیں۔"),
         "English": ("Dear {p},\nA reminder from {b}: the following invoices are past their due date:\n{l}\nTotal: {c} {t}.\n",
                     "Please pay this week or let us know the payment date. Thank you.",
                     "Please pay by tomorrow, otherwise further supply may be held. If you have already paid, please send the receipt.")}
    head, polite, firm = T[lang]
    msg = head.format(p=party, b=biz, l=lines, c=cur, t=f"{tot:,.0f}") + (polite if tone == "Polite" else firm)
    if key:
        sysm = (f"You write short WhatsApp payment reminders for a Pakistani distributor. Use ONLY the facts given: names, invoice numbers, amounts, dates. "
                f"Never invent numbers, discounts or penalties. Language: {lang}. Tone: {tone}. Under 90 words. Output only the message.")
        out = _ai_msg(sysm, f"Retailer: {party}. Business: {biz}. Currency: {cur}. Total overdue: {tot:,.0f}.\nInvoices:\n{lines}", key)
        if not out.startswith(("AI service error", "Could not reach")):
            return out
    return msg


def load_sample():
    """Button callback: load synthetic demo data."""
    today = date.today()
    st.session_state.update(sample=make_sample(today), synthetic=True, asof=today, chat=[], insights="",
                            opening_cash=2_000_000.0, min_cash=1_000_000.0, known_df=empty_known(),
                            biz_name="Demo Distributors (SYNTHETIC)", currency="PKR")


def cash_fig(x, close, lo, hi, thr, h=320):
    f = go.Figure()
    f.add_scatter(x=x, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    f.add_scatter(x=x, y=lo, line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,.15)", name="80% range")
    f.add_scatter(x=x, y=close, mode="lines+markers", name="Expected cash", line=dict(color="#0f766e", width=3))
    f.add_scatter(x=x, y=[thr] * len(x), mode="lines", name="Minimum cash", line=dict(color="#e4572e", dash="dash"))
    f.update_layout(height=h, margin=dict(l=56, r=10, t=24, b=32), legend=dict(orientation="h", y=1.14), hovermode="x unified")
    return f


def flow_fig(x, inn, out, h=320):
    f = go.Figure([go.Bar(x=x, y=inn, name="Money in", marker_color="#0f766e"), go.Bar(x=x, y=-np.asarray(out), name="Money out", marker_color="#e4572e")])
    f.update_layout(height=h, barmode="relative", margin=dict(l=56, r=10, t=24, b=32), legend=dict(orientation="h", y=1.14), hovermode="x unified")
    return f


def build_context(c):
    """AI prompt context, built ONLY from calculated results."""
    m, ml, r, p = c["m"], c["ml"], c["m"]["rec"], c["m"]["pay"]
    acc = "n/a" if ml["acc"] is None else f"{ml['acc']:.0f}%"
    L = [f"[Workspace] Business: {c['biz']}. Currency: {c['cur']}. As-of date: {m['asof']:%Y-%m-%d}. Opening cash: {c['opening']:,.0f}. Minimum cash: {c['threshold']:,.0f}. "
         f"Data type: {'SYNTHETIC demo data (not real)' if c['synthetic'] else 'user-uploaded data'}.",
         f"[Receivables] Invoiced {r['total']:,.0f}; received {r['paid']:,.0f}; outstanding {r['outstanding']:,.0f} (current {r['current']:,.0f}, overdue {r['overdue']:,.0f}).",
         "[Ageing of open invoices]\n" + csv_text(c["ageing"]),
         "[Retailer balances]\n" + csv_text(m["ret_bal"][["Retailer", "Outstanding", "Overdue"]], 25),
         f"[Payables] Billed {p['total']:,.0f}; paid {p['paid']:,.0f}; outstanding {p['outstanding']:,.0f} (overdue {p['overdue']:,.0f}).",
         "[Supplier balances]\n" + csv_text(m["sup_bal"][["Supplier", "Outstanding", "Overdue"]]),
         f"[Forecast] Model: {ml['best']} (machine learning). Back-tested accuracy: {acc}. Minimum cash {c['threshold']:,.0f}.\n"
         "[13-week forecast; Chance = % chance cash closes below minimum]\n" + csv_text(ml["path"][["Week", "Inflow", "Outflow", "Closing", "P10", "P90", "Chance"]]),
         "[28-day forecast]\n" + csv_text(c["dd"][["Date", "Inflows", "Outflows", "Closing cash", "Chance %"]]),
         "[Accuracy by horizon]\n" + csv_text(ml["tbl"]), c.get("extra", "")]
    return "\n\n".join(L)


def build_report(c):
    m, ml, r, p = c["m"], c["ml"], c["m"]["rec"], c["m"]["pay"]
    summary = pd.DataFrame([
        ("Business", c["biz"]), ("Currency", c["cur"]), ("As-of date", f"{m['asof']:%Y-%m-%d}"),
        ("Data type", "SYNTHETIC demo data - not real" if c["synthetic"] else "User-uploaded data"),
        ("Opening cash", c["opening"]), ("Minimum cash", c["threshold"]), ("Forecast model", ml["best"]),
        ("Back-tested accuracy %", "n/a" if ml["acc"] is None else round(ml["acc"], 1)),
        ("Receivables: outstanding", r["outstanding"]), ("Receivables: overdue", r["overdue"]),
        ("Payables: outstanding", p["outstanding"]), ("Payables: overdue", p["overdue"]),
        ("Lowest closing cash (13 weeks)", float(ml["fc"]["Closing cash"].min())), ("Note", DISCLAIMER)], columns=["Item", "Value"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        sheets = {"Summary": summary, "Forecast 13 weeks": tidy(ml["path"].merge(ml["fc"][["Week", "Week start"]], on="Week")),
                  "Forecast 28 days": tidy(c["dd"]), "Accuracy": ml["tbl"], "Collect first": tidy(c["act"]["collect"]), "Delay bills": tidy(c["act"]["defer"]), "Backtest detail": tidy(ml["detail"]),
                  "Receivables": tidy(inv_view(m["open_inv"])), "Retailer Balances": m["ret_bal"],
                  "Payables": tidy(bill_view(m["open_bills"])), "Supplier Balances": m["sup_bal"],
                  "Macro news": pd.DataFrame(c["mc"]["news"], columns=["Source", "Headline", "Signal", "Link"])}
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(len(str(x.value)) if x.value is not None else 0 for x in col) + 2)
    return buf.getvalue()


# =====================================================================








# =====================================================================
# 5. SYNTHETIC SAMPLE DATA
# =====================================================================
def make_sample(today):
    """One FICTIONAL distributor: 20 retailers, 5 suppliers, ~6 months. Synthetic - not real."""
    rng = np.random.default_rng(42)
    today = pd.Timestamp(today).normalize()
    start = today - pd.Timedelta(days=182)
    day = lambda n: pd.Timedelta(days=int(n))

    names = ["Al-Noor General Store", "Bismillah Kiryana", "Madina Traders", "Rehman Mart", "Lahore Fresh Mart",
             "Gulshan Super Store", "Khan Brothers", "Punjab Wholesale Hub", "Star Kiryana", "City Mart Demo",
             "Zamzam Traders", "Hafeez Store", "Ali Baba Mart", "Faisal Super Mart", "Pak Grocery Demo",
             "Sunrise Retail", "Malik & Sons", "Taj Kiryana", "Noman Traders (new)", "Saeed Mart (new)"]
    prof = []   # (credit days, mean delay, delay spread, size factor)
    for i in range(20):
        if i < 8:
            prof.append((15 if i % 2 else 30, rng.uniform(0, 3), 2.5, rng.uniform(0.6, 1.6)))     # good payers
        elif i < 15:
            prof.append((30, rng.uniform(8, 14), 5, rng.uniform(0.8, 1.8)))                       # average payers
        else:
            prof.append((30, rng.uniform(25, 38), 9, rng.uniform(1.2, 2.2)))                      # slow payers

    inv, cpay = [], []
    for i, name in enumerate(names):
        terms, mu, sd, size = prof[i]
        for wk in range(22 if i >= 18 else 0, 26):          # last two retailers are new customers
            if rng.random() > 0.5:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d > today:
                continue
            amt = float(round(rng.lognormal(np.log(380000 * size), 0.35), -2))
            iid = f"INV-{len(inv) + 1:04d}"
            if rng.random() < 0.25:                          # cash sale, paid the same day
                inv.append((iid, name, d, d, amt))
                cpay.append((f"RCP-{len(cpay) + 1:04d}", iid, name, d, amt))
                continue
            due = d + day(terms)
            drift = wk * 0.9 if i in (2, 5) else 0           # two retailers getting slower over time
            pay_day = due + day(max(-3, round(rng.normal(mu + drift, sd))))
            inv.append((iid, name, d, due, amt))
            if rng.random() < 0.3:                           # partial payment, balance paid later
                part = float(round(amt * rng.uniform(0.4, 0.7), -2))
                chunks = [(pay_day, part), (pay_day + day(rng.integers(10, 30)), amt - part)]
            else:
                chunks = [(pay_day, amt)]
            for pdate, a in chunks:
                if pdate <= today:
                    cpay.append((f"RCP-{len(cpay) + 1:04d}", iid, name, pdate, a))

    suppliers = [("Karakoram Foods Ltd (demo)", 30), ("Indus Beverages Co (demo)", 30), ("Himalaya Dairy Foods (demo)", 45),
                 ("Sapphire Snacks (demo)", 45), ("Crescent Home Care (demo)", 30)]
    bills, spay = [], []

    def add_bill(name, d, terms, amt):
        bid = f"BILL-{len(bills) + 1:04d}"
        due = d + day(terms)
        bills.append((bid, name, d, due, amt))
        pay_day = due + day(max(-2, round(rng.normal(4, 3))))
        if rng.random() < 0.15:
            part = float(round(amt * 0.7, -3))
            chunks = [(pay_day, part), (pay_day + day(15), amt - part)]
        else:
            chunks = [(pay_day, amt)]
        for pdate, a in chunks:
            if pdate <= today:
                spay.append((f"SPY-{len(spay) + 1:04d}", bid, name, pdate, a))

    for name, terms in suppliers:
        for wk in range(26):
            if rng.random() > 0.9:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d <= today:
                add_bill(name, d, terms, float(round(rng.uniform(750000, 1000000), -3)))
    # two large seasonal stock orders just placed -> big payments fall due in the forecast window
    add_bill("Karakoram Foods Ltd (demo)", today - day(2), 30, 5500000.0)
    add_bill("Indus Beverages Co (demo)", today - day(3), 45, 3800000.0)

    exp = []
    def add_exp(cat, d, base):
        exp.append((f"EXP-{len(exp) + 1:04d}", cat, d, float(round(base * rng.uniform(0.95, 1.05), -2))))
    for k in range(183):
        d = start + day(k)
        if d > today:
            break
        if d.day == 1:
            add_exp("Salaries", d, 700000)
        if d.day == 5:
            add_exp("Warehouse rent", d, 250000)
        if d.day == 10:
            add_exp("Utilities", d, 90000)
        if d.day == 15:
            add_exp("Marketing", d, 60000)
        if d.weekday() == 0:
            add_exp("Transport & fuel", d, 140000)
            add_exp("Miscellaneous", d, 30000)

    mk = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    return {"sales": mk(inv, SCHEMAS["sales"]["cols"]), "cust_pay": mk(cpay, SCHEMAS["cust_pay"]["cols"]),
            "bills": mk(bills, SCHEMAS["bills"]["cols"]), "sup_pay": mk(spay, SCHEMAS["sup_pay"]["cols"]),
            "expenses": mk(exp, SCHEMAS["expenses"]["cols"])}




def clear_sample():
    st.session_state.update(synthetic=False, sample=None, chat=[], insights="")


# =====================================================================
# 6. AI HELPERS (Groq) - the AI only explains numbers calculated above
# =====================================================================
SYSTEM_PROMPT = """You are the AI assistant inside CashFlow AI, a cash-flow intelligence tool for an FMCG distributor in Pakistan.
Rules you must follow:
1. Use ONLY the data provided in the CONTEXT below. Never invent numbers and never do new calculations; quote figures exactly as given.
2. If the answer is not in the context, say exactly: "That information is not available in the uploaded data".
3. Use simple business language that a non-technical business owner understands.
4. At the end of every answer, cite which section(s) of the context the answer came from, e.g. (Source: Forecast, Shortage alerts).
5. Never execute transactions or promise outcomes. You only explain the numbers and suggest what the owner may want to review.
6. Forecasts are estimates; mention the back-tested accuracy from the context when talking about the future. If the data is marked SYNTHETIC, say it is demo data.
Keep answers short (under 200 words)."""


def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = ""
    return key or st.session_state.get("sidebar_key", "")


def ask_groq(system_prompt, messages, api_key, max_tokens=700):
    """Calls the free Groq API (OpenAI-compatible endpoint)."""
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                          json={"model": GROQ_MODEL, "temperature": 0.2, "max_tokens": max_tokens,
                                "messages": [{"role": "system", "content": system_prompt}] + messages},
                          timeout=60)
        if r.status_code != 200:
            return (f"AI service error ({r.status_code}): {r.text[:300]} - check your API key and the model name "
                    f"(GROQ_MODEL at the top of app.py).")
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Could not reach the AI service: {e}"


def csv_text(df, n=None):
    d = df.head(n).copy() if n else df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(1)
    return d.to_csv(index=False)




# =====================================================================
# 7. EXCEL REPORT
# =====================================================================
def tidy(df):
    d = df.copy()
    for col in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[col]):
            d[col] = d[col].dt.strftime("%Y-%m-%d")
    return d




# =====================================================================
# 8. STREAMLIT USER INTERFACE
# =====================================================================






def show(df, money=(), pct=(), dec1=()):
    """Shows a table with readable number and date formats (large HTML table)."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%d-%b-%Y")
        elif d[c].dtype == object or str(d[c].dtype) == "category":
            d[c] = d[c].astype(str).map(htmllib.escape)
            if "risk" in str(c).lower():
                d[c] = d[c].map(lambda v: f'<span class="bdg b-{v.split()[0].strip("()/")}">{v}</span>')
    fmt = {c: "{:,.0f}" for c in money if c in d.columns}
    fmt.update({c: "{:.0%}" for c in pct if c in d.columns})
    fmt.update({c: "{:.1f}" for c in dec1 if c in d.columns})
    try:
        t = d.style.format(fmt, na_rep="-").hide(axis="index").to_html()
        t = re.sub(r"\s*\n\s*", "", t)
        st.markdown(f'<div class="tbl-wrap">{t}</div>', unsafe_allow_html=True)
    except Exception:
        st.dataframe(d.style.format(fmt), hide_index=True)


def money(x):
    return f"{st.session_state['currency']} {x:,.0f}"


def callout(kind, title, body):
    """Large, high-contrast notice box. kind: warn | info | danger | ok."""
    ico = {"warn": "!", "info": "i", "danger": "!", "ok": "&#10003;"}[kind]
    st.markdown(f'<div class="callout {kind}"><div class="c-ico">{ico}</div><div><div class="c-title">{title}</div>'
                f'<div class="c-body">{body}</div></div></div>', unsafe_allow_html=True)






# =====================================================================
# 9. MACRO SIGNALS, ONE-PICTURE DASHBOARD
# =====================================================================


# ---- Pakistan macro + news signals (free public sources; every source can fail safely)
NEG_WORDS = ["inflation", "devalu", "deprecia", "hike", "surge", "shortage", "strike", "flood", "default", "tax", "levy", "duty",
             "imf", "load shedding", "crisis", "deficit", "protest", "closure", "ban", "restriction", "costlier", "increase in price"]
POS_WORDS = ["cut", "decline", "eases", "ease", "drops", "falls", "rally", "surplus", "relief", "growth", "reserves rise",
             "improves", "stabil", "cheaper", "rebound", "gains", "inflows"]
NEWS_FEEDS = [("Dawn Business", "https://www.dawn.com/feeds/business"),
              ("Business Recorder", "https://www.brecorder.com/feeds/latest-news"),
              ("Express Tribune", "https://tribune.com.pk/feed/business")]


@st.cache_data(ttl=3600, show_spinner="Reading latest Pakistan economy and news signals...")
def get_macro():
    o = dict(cpi=None, cpi_yr="", gdp=None, gdp_yr="", dep=None, usd=None, news=[], neg_share=50.0, notes=[])

    def wb(code):
        try:
            j = requests.get(f"https://api.worldbank.org/v2/country/PAK/indicator/{code}?format=json&per_page=6", timeout=8).json()
            return [(x["date"], float(x["value"])) for x in j[1] if x["value"] is not None]
        except Exception:
            o["notes"].append(f"World Bank {code} not reachable")
            return []
    v = wb("FP.CPI.TOTL.ZG")
    if v:
        o["cpi_yr"], o["cpi"] = v[0]
    v = wb("NY.GDP.MKTP.KD.ZG")
    if v:
        o["gdp_yr"], o["gdp"] = v[0]
    v = wb("PA.NUS.FCRF")
    if len(v) >= 2 and v[1][1] > 0:
        o["dep"] = (v[0][1] / v[1][1] - 1) * 100
    try:
        o["usd"] = float(requests.get("https://open.er-api.com/v6/latest/USD", timeout=8).json()["rates"]["PKR"])
    except Exception:
        o["notes"].append("Live USD/PKR not reachable")
    neg = pos = 0
    for src, url in NEWS_FEEDS:
        try:
            root = ET.fromstring(requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"}).content)
            for it in list(root.iter("item"))[:10]:
                t, low = (it.findtext("title") or "").strip(), (it.findtext("title") or "").lower()
                n_, p_ = sum(w in low for w in NEG_WORDS), sum(w in low for w in POS_WORDS)
                tag = "Pressure" if n_ > p_ else ("Relief" if p_ > n_ else "Neutral")
                neg, pos = neg + (tag == "Pressure"), pos + (tag == "Relief")
                o["news"].append(dict(Source=src, Headline=t, Signal=tag, Link=(it.findtext("link") or "").strip()))
        except Exception:
            o["notes"].append(f"{src} feed not reachable")
    if neg + pos:
        o["neg_share"] = 100.0 * neg / (neg + pos)
    return o


def macro_stress(mc, cpi_override=0.0):
    """0-1 stress score: 40% inflation, 30% PKR weakness, 30% share of 'pressure' headlines."""
    cpi = cpi_override if cpi_override > 0 else mc["cpi"]
    c1 = min(max(cpi, 0) / 30, 1) if cpi is not None else 0.0
    c2 = min(max(mc["dep"] or 0, 0) / 25, 1)
    c3 = mc["neg_share"] / 100 if mc["news"] else 0.0
    return 0.4 * c1 + 0.3 * c2 + 0.3 * c3, cpi


# ---- all-in-one HTML dashboard
try:
    from plotly.offline import get_plotlyjs_version
    PLOTLY_VER = get_plotlyjs_version()
except Exception:
    PLOTLY_VER = "2.35.2"

# ---- One Picture dashboard: money owed to you -> cash ahead -> money you owe
def fm(x, cur):
    a = abs(x)
    t = f"{a / 1e6:,.2f}M" if a >= 1e6 else (f"{a / 1e3:,.0f}K" if a >= 1e3 else f"{a:,.0f}")
    return f"{'-' if x < 0 else ''}{cur} {t}"


DASH_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Source+Sans+3:wght@400;600;700&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Source Sans 3',Segoe UI,sans-serif;background:#eef3f2;color:#102a2e;font-size:14px;padding:4px}
h1,h3,.v{font-family:Sora,Segoe UI,sans-serif}
header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;background:#102a2e;color:#fff;padding:12px 16px;border-radius:10px}
h1{font-size:18px}header small{color:#a9cfca;font-size:13px}
button{font:700 13px 'Source Sans 3',sans-serif;border:1px solid #5f8f8a;background:transparent;color:#fff;padding:7px 16px;cursor:pointer}
button.on{background:#e9a100;border-color:#e9a100;color:#102a2e}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);background:#fff;margin:8px 0;border-radius:10px}
.kpi{padding:10px 14px;border-right:1px solid #dbe6e4}.kpi b{display:block;font-weight:600;color:#557175}
.kpi .v{font-size:19px;font-weight:700}.kpi small{color:#557175}.bad .v{color:#c23f1a}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:8px}
section{background:#fff;border-radius:10px;padding:8px 8px 2px;min-width:0}
h3{font-size:13px;padding:0 4px 2px}
.s3{grid-column:span 3}.s4{grid-column:span 4}.s6{grid-column:span 6}.s8{grid-column:span 8}.s12{grid-column:span 12}
ul{list-style:none;padding:2px 4px 8px}li{padding:4px 0;border-bottom:1px solid #e6eeed}
@media(max-width:900px){section{grid-column:span 12}.kpis{grid-template-columns:repeat(2,1fr)}}
"""


def dash_html(c):
    m, ml, mc, cur, thr, op = c["m"], c["ml"], c["mc"], c["cur"], c["threshold"], c["opening"]
    r, p, path, dd = m["rec"], m["pay"], ml["path"], c["dd"]
    INK, TEAL, CORAL, GOLD, PALE = "#102a2e", "#0f766e", "#e4572e", "#e9a100", "#b7d8d3"

    def spec(fig, h, **kw):
        fig.update_layout(template="none", height=h, margin=dict(l=52, r=10, t=26, b=34), paper_bgcolor="#fff", plot_bgcolor="#fff",
                          font=dict(family="Source Sans 3, Segoe UI, sans-serif", size=12, color=INK),
                          legend=dict(orientation="h", x=0, y=1.12), xaxis=dict(automargin=True),
                          yaxis=dict(automargin=True, gridcolor="#e6eeed"))
        fig.update_layout(**kw)
        return json.loads(fig.to_json())

    def period(x, inn, out, close, lo, hi, chance):
        x, inn, out, close = list(x), [float(v) for v in inn], [float(v) for v in out], [float(v) for v in close]
        cash = go.Figure()
        cash.add_scatter(x=x, y=list(hi), line=dict(width=0), showlegend=False, hoverinfo="skip")
        cash.add_scatter(x=x, y=list(lo), line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,.15)", name="Likely range")
        cash.add_scatter(x=x, y=close, name="Expected cash", mode="lines+markers", line=dict(color=TEAL, width=3))
        cash.add_scatter(x=x, y=[thr] * len(x), name="Minimum cash", mode="lines", line=dict(color=CORAL, dash="dash"))
        bridge = go.Figure(go.Waterfall(x=["Opening", "Money in", "Money out", "Closing"], measure=["absolute", "relative", "relative", "total"],
                                        y=[op, sum(inn), -sum(out), 0], text=[fm(v, "") for v in (op, sum(inn), -sum(out), close[-1])],
                                        textposition="outside", cliponaxis=False, increasing=dict(marker_color=TEAL),
                                        decreasing=dict(marker_color=CORAL), totals=dict(marker_color=INK)))
        flow = go.Figure([go.Bar(x=x, y=inn, name="Money in", marker_color=TEAL), go.Bar(x=x, y=[-v for v in out], name="Money out", marker_color=CORAL)])
        ch = [round(float(v)) for v in chance]
        risk = go.Figure(go.Bar(x=x, y=ch, marker_color=[CORAL if v >= 50 else GOLD if v >= 20 else TEAL for v in ch]))
        return dict(cash=spec(cash, 290, hovermode="x unified"), bridge=spec(bridge, 290, showlegend=False),
                    flow=spec(flow, 250, barmode="relative"), risk=spec(risk, 250, yaxis=dict(range=[0, 105], ticksuffix="%")))

    weeks = [f"{d:%d %b}" for d in c["fc"]["Week start"]]
    views = {"w": period(weeks, path["Inflow"], path["Outflow"], path["Closing"], path["P10"], path["P90"], path["Chance"]),
             "d": period([f"{d:%d %b}" for d in dd["Date"]], dd["Inflows"], dd["Outflows"], dd["Closing cash"], dd["P10"], dd["P90"], dd["Chance %"])}

    def parties(df, name):
        d = df.head(7).iloc[::-1]
        y = [str(v)[:22] for v in d[name]]
        f = go.Figure([go.Bar(y=y, x=d["Overdue"].tolist(), name="Overdue", orientation="h", marker_color=CORAL),
                       go.Bar(y=y, x=(d["Outstanding"] - d["Overdue"]).tolist(), name="Not yet due", orientation="h", marker_color=PALE)])
        return spec(f, 260, barmode="stack")

    ag, t = c["ageing"], ml["tbl"]
    still = {"ageing": spec(go.Figure(go.Bar(x=ag["Days overdue"].astype(str).tolist(), y=ag["Outstanding"].tolist(),
                                             marker_color=[TEAL, GOLD, GOLD, CORAL, CORAL])), 260),
             "ret": parties(m["ret_bal"], "Retailer"), "sup": parties(m["sup_bal"], "Supplier")}
    if len(t):
        still["acc"] = spec(go.Figure([go.Bar(y=list(t["Model"]), x=t["Accuracy %"].tolist(), name=ml["best"], orientation="h", marker_color=TEAL),
                                       go.Bar(y=list(t["Model"]), x=t["Simple average %"].tolist(), name="Simple average", orientation="h", marker_color=PALE)]),
                            260, barmode="group", xaxis=dict(range=[0, 105], automargin=True))

    low = int(path["Closing"].values.argmin())
    peak = float(path["Chance"].max())
    kpis = [("Cash today", fm(op, cur), f"minimum {fm(thr, cur)}", False),
            ("Owed to you", fm(r["outstanding"], cur), f"{fm(r['overdue'], cur)} overdue", False),
            ("You owe", fm(p["outstanding"], cur), f"{fm(p['overdue'], cur)} overdue", False),
            ("Lowest in 13 weeks", fm(path["Closing"].min(), cur), f"week of {weeks[low]}", path["Closing"].min() < thr),
            ("Cash after 28 days", fm(dd["Closing cash"].iloc[-1], cur), f"by {dd['Date'].iloc[-1]:%d %b}", dd["Closing cash"].iloc[-1] < thr),
            ("Peak shortage chance", f"{peak:.0f}%", "accuracy n/a" if ml["acc"] is None else f"{ml['best']} accuracy {ml['acc']:.0f}%", peak >= 50)]
    kp = "".join(f'<div class="kpi {"bad" if bad else ""}"><b>{a}</b><div class="v">{v}</div><small>{s}</small></div>' for a, v, s, bad in kpis)

    esc = htmllib.escape
    todo = [f"Follow up {esc(str(x.Retailer))}: {fm(x.Overdue, cur)} overdue"
            for x in m["ret_bal"].sort_values("Overdue", ascending=False).head(3).itertuples() if x.Overdue > 0]
    if len(m["open_bills"]):
        big = m["open_bills"].sort_values("balance", ascending=False).iloc[0]
        todo.append(f"Plan the largest bill: {esc(str(big['party']))}, {fm(big['balance'], cur)}, due {big['due_date']:%d %b}")
    news = [f"{esc(n['Headline'][:95])} ({n['Signal']})" for n in mc["news"][:4]] or ["News feeds are not reachable right now."]
    li = lambda rows: "<ul>" + "".join(f"<li>{v}</li>" for v in rows) + "</ul>"
    box = lambda i, title, span: f'<section class="s{span}"><h3>{title}</h3><div id="{i}"></div></section>'
    grid = (box("cash", "Where your cash is heading", 8) + box("bridge", "How you get there", 4)
            + box("flow", "Money in and out", 8) + box("risk", "Chance of falling below minimum", 4)
            + box("ageing", "How late customers are", 3) + box("ret", "Who owes you", 3) + box("sup", "Whom you owe", 3)
            + (box("acc", "Model vs simple average (accuracy %)", 3) if len(t) else '<section class="s3"><h3>Forecast accuracy</h3><ul><li>Needs about 14 weeks of history.</li></ul></section>')
            + f'<section class="s6"><h3>What to do next</h3>{li(todo or ["No overdue retailers or open bills."])}</section>'
            + f'<section class="s6"><h3>Economy and news (stress {c["stress"] * 100:.0f}%)</h3>{li(news)}</section>')
    data = json.dumps(dict(views=views, still=still)).replace("</", "<\\/")
    js = """
const D=__DATA__, cfg={displayModeBar:false,responsive:true}, linked=['cash','flow','risk'];
const draw=(i,f)=>Plotly.react(i,f.data,f.layout,cfg);
function show(k){for(const i in D.views[k])draw(i,D.views[k][i]);
 document.querySelectorAll('button').forEach(b=>b.className=b.dataset.k===k?'on':'');}
show('w'); for(const i in D.still)draw(i,D.still[i]);
let busy=false;
linked.forEach(a=>{const el=document.getElementById(a);
 el.on('plotly_hover',e=>{if(busy)return;busy=true;const n=e.points[0].pointNumber;
  linked.filter(b=>b!==a).forEach(b=>Plotly.Fx.hover(b,[{curveNumber:b==='cash'?2:0,pointNumber:n}]));busy=false;});
 el.on('plotly_unhover',()=>linked.forEach(b=>Plotly.Fx.unhover(b)));});
""".replace("__DATA__", data)
    return (f'<html><head><meta charset="utf-8"><script src="https://cdn.plot.ly/plotly-{PLOTLY_VER}.min.js"></script><style>{DASH_CSS}</style></head><body>'
            f'<header><div><h1>{esc(c["biz"])}: cash at a glance</h1><small>As of {m["asof"]:%d %b %Y}. Hover a date to link the charts.</small></div>'
            f'<div><button data-k="w" onclick="show(\'w\')">13 weeks</button><button data-k="d" onclick="show(\'d\')">28 days</button></div></header>'
            f'<div class="kpis">{kp}</div><div class="grid">{grid}</div><script>{js}</script></body></html>')


# =====================================================================
# 10. DENORMALISED FILE -> 5 RELATED TABLES  (+ strong data cleaning)
# =====================================================================
FILES = {"sales": "sales_invoices.csv", "cust_pay": "customer_payments.csv", "bills": "supplier_bills.csv",
         "sup_pay": "supplier_payments.csv", "expenses": "expenses.csv"}
_NULLS = {"", "-", "--", "---", "n/a", "na", "n.a", "nan", "none", "null", "nil", "?", "#n/a", "#ref!", "#value!", "undefined", "tbd"}
_TOTAL = re.compile(r"(grand |sub ?)?totals?:?|sum|balance (b/f|c/f)", re.I)
LABELS = {"inv_id": "Invoice ID", "retailer": "Retailer", "inv_date": "Invoice date", "inv_due": "Invoice due date", "inv_amount": "Invoice amount",
          "rcpt_id": "Customer payment ID", "rcpt_date": "Customer payment date", "rcpt_amount": "Customer payment amount",
          "bill_id": "Bill ID", "supplier": "Supplier", "bill_date": "Bill date", "bill_due": "Bill due date", "bill_amount": "Bill amount",
          "spay_id": "Supplier payment ID", "spay_date": "Supplier payment date", "spay_amount": "Supplier payment amount",
          "exp_id": "Expense ID", "exp_cat": "Expense category", "exp_date": "Expense date", "exp_amount": "Expense amount",
          "id": "ID (generic)", "party": "Party (generic)", "date": "Date (generic)", "due": "Due date (generic)", "amount": "Amount (generic)",
          "ref": "Reference to invoice/bill", "cat": "Category (generic)"}
SPEC = {"sales": dict(id=("inv_id", "id"), party=("retailer", "party"), date=("inv_date", "date"), due=("inv_due", "due"), amount=("inv_amount", "amount")),
        "cust_pay": dict(id=("rcpt_id", "id"), ref=("ref", "inv_id"), party=("retailer", "party"), date=("rcpt_date", "date"), amount=("rcpt_amount", "amount")),
        "bills": dict(id=("bill_id", "id"), party=("supplier", "party"), date=("bill_date", "date"), due=("bill_due", "due"), amount=("bill_amount", "amount")),
        "sup_pay": dict(id=("spay_id", "id"), ref=("ref", "bill_id"), party=("supplier", "party"), date=("spay_date", "date"), amount=("spay_amount", "amount")),
        "expenses": dict(id=("exp_id", "id"), cat=("exp_cat", "cat"), date=("exp_date", "date"), amount=("exp_amount", "amount"))}
_GENERIC = {"id", "party", "date", "amount"}
_TYPE_NAMES = {"type", "doc_type", "document_type", "entry_type", "transaction_type", "txn_type", "record_type", "voucher_type", "trans_type", "kind"}
_REF_NAMES = {"ref", "ref_id", "ref_no", "reference", "reference_no", "reference_id", "invoice_ref", "bill_ref"}


def _hnorm(h):
    return re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKC", str(h)).lower()).strip("_")


def _txt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    t = unicodedata.normalize("NFKC", str(v)).replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return np.nan if t.lower() in _NULLS else t


def to_amount(series):
    def f(v):
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return float(v)
        if pd.isna(v):
            return np.nan
        t = str(v).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = re.sub(r"(?i)\b(pkr|rs\.?|rupees?|usd|inr)\b|[₨$€£]", "", t).replace(",", "").replace(" ", "")
        mm = re.search(r"-?\d+(?:\.\d+)?", t)
        if not mm:
            return np.nan
        x = float(mm.group())
        return -abs(x) if neg else x
    return series.map(f).astype(float)


def to_dates(series):
    s = series.copy()
    plain = s.map(lambda v: v if isinstance(v, (int, float, str, np.integer, np.floating)) and not isinstance(v, bool) else np.nan)
    num = pd.to_numeric(plain, errors="coerce")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    ser = num.between(20000, 60000)                                   # Excel serial numbers
    out[ser] = pd.Timestamp("1899-12-30") + pd.to_timedelta(num[ser], unit="D")
    rest = ~ser & s.notna()
    if rest.any():
        txt = s[rest].astype(str).str.strip()
        iso = txt.str.match(r"\d{4}-\d{1,2}-\d{1,2}")
        out.loc[txt[iso].index] = pd.to_datetime(txt[iso].str.split(r"[ T]").str[0], format="%Y-%m-%d", errors="coerce")
        txt, best = txt[~iso], None
        for dfirst in (True, False):                                  # pick the day/month order that reads more rows
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = pd.to_datetime(txt, errors="coerce", dayfirst=dfirst, format="mixed")
            if best is None or p.notna().sum() > best.notna().sum():
                best = p
        out.loc[txt.index] = best
    out = out.dt.normalize()
    out[out.notna() & ((out.dt.year < 2000) | (out.dt.year > date.today().year + 2))] = pd.NaT
    return out


def clean_id(series):
    def f(v):
        if pd.isna(v):
            return np.nan
        t = re.sub(r"\s+", "", re.sub(r"\.0+$", "", str(v).strip().upper()))
        return t or np.nan
    return series.map(f)


def canon_map(series, log=None, label=""):
    """Merges spelling variants (case, spaces, punctuation, tiny typos) into one clean name."""
    s = series.dropna().astype(str)
    if s.empty:
        return {}
    key = lambda t: re.sub(r"\s+", " ", re.sub(r"\b(ltd|limited|pvt|private|co|company|the)\b", "",
                                                re.sub(r"[^a-z0-9]+", " ", t.lower().replace("&", " and ")))).strip() or t.lower()
    keys = s.map(key)
    canon, kmap = [], {}
    for k in keys.value_counts().index:
        hit = next((c for c in canon if difflib.SequenceMatcher(None, k, c).ratio() >= 0.93), None)
        if hit is None:
            canon.append(k)
        kmap[k] = hit or k
    grp = keys.map(kmap)
    disp = s.groupby(grp).agg(lambda x: x.value_counts().index[0]).map(lambda t: t.title() if (t.isupper() or t.islower()) else t)
    mp = {o: disp[g] for o, g in zip(s, grp)}
    changed = sum(1 for o, v in mp.items() if o != v)
    if log is not None and changed:
        log.append(("info", f"{label}: {changed} spelling variant(s) merged into {len(set(mp.values()))} clean names"))
    return mp


def apply_map(series, mp):
    return series.map(lambda v: mp.get(str(v), v) if pd.notna(v) else v)


def deep_clean_frame(raw, log):
    """Generic cleaning: headers, hidden characters, placeholders, empty/repeated-header/total rows, exact duplicates."""
    df = raw.copy()
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        n = _hnorm(c) or f"col_{i}"
        cols.append(n if n not in seen else f"{n}_{seen[n] + 1}")
        seen[n] = seen.get(n, 0) + 1
    df.columns = cols
    n0 = len(df)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(_txt)
    df = df.dropna(how="all").dropna(axis=1, how="all")
    names = set(df.columns)
    hdr = df.apply(lambda r: sum(isinstance(v, str) and _hnorm(v) in names for v in r.values) >= max(2, len(names) // 3), axis=1)
    tot = df.apply(lambda r: any(isinstance(v, str) and _TOTAL.fullmatch(v) for v in r.values), axis=1)
    if int(hdr.sum()):
        log.append(("info", f"{int(hdr.sum())} repeated header row(s) removed"))
    if int(tot.sum()):
        log.append(("info", f"{int(tot.sum())} total/sub-total row(s) removed"))
    df = df[~(hdr | tot)]
    d = int(df.duplicated().sum())
    if d:
        log.append(("info", f"{d} exact duplicate row(s) removed"))
        df = df.drop_duplicates()
    if n0 - len(df):
        log.append(("info", f"Rows kept: {len(df):,} of {n0:,}"))
    return df.reset_index(drop=True)


def deep_clean_table(key, raw):
    """Strong cleaning for the normal five-file upload (before clean_table validates)."""
    sch, log = SCHEMAS[key], []
    df = deep_clean_frame(raw, log)
    for c in sch["dates"]:
        if c in df:
            df[c] = to_dates(df[c])
    if "amount" in df:
        df["amount"] = to_amount(df["amount"])
    for c in sch["cols"]:
        if c in df and c.endswith("_id"):
            df[c] = clean_id(df[c])
    return df, [(lv, f"{sch['label']}: {tx}") for lv, tx in log if lv == "warning"]


def classify_col(name):
    t = set(name.split("_"))
    if name in _TYPE_NAMES:
        return "type"
    if name in _REF_NAMES or t & {"against", "linked", "applied"}:
        return "ref"
    ent = ("AP" if t & {"supplier", "vendor", "purchase", "purchases", "procurement", "payable", "payables"} else
           "EXP" if t & {"expense", "expenses", "exp", "opex", "overhead"} else
           "AR" if t & {"customer", "retailer", "client", "shop", "sale", "sales", "invoice", "inv", "receipt", "receipts", "receivable",
                        "collection", "buyer", "dealer", "outlet"} else
           "AP" if "bill" in t else None)
    kind = "pay" if t & {"payment", "payments", "paid", "receipt", "receipts", "received", "rcpt", "collection", "payout", "pay", "settlement", "settled"} else "doc"
    attr = ("due" if "due" in t else "date" if t & {"date", "dated", "on", "day"} else
            "amount" if t & {"amount", "amt", "total", "value", "price", "cost", "paid", "received", "debit", "credit", "sum", "sales", "sale", "revenue", "purchases", "purchase"} else
            "id" if t & {"id", "no", "number", "num", "code", "voucher", "vch"} else
            "name" if t & {"name", "party", "customer", "retailer", "client", "shop", "buyer", "dealer", "outlet", "supplier", "vendor", "company", "store", "account"} else
            "cat" if t & {"category", "head", "group"} else None)
    if attr is None:
        return None
    if ent is None:
        return {"id": "id", "name": "party", "date": "date", "due": "due", "amount": "amount", "cat": "cat"}[attr] if kind == "doc" else \
               {"id": "rcpt_id", "name": "retailer", "date": "rcpt_date", "amount": "rcpt_amount"}.get(attr)
    if ent == "EXP":
        return {"id": "exp_id", "date": "exp_date", "amount": "exp_amount", "cat": "exp_cat", "name": "exp_cat"}.get(attr)
    pre = {"AR": ("inv", "rcpt", "retailer"), "AP": ("bill", "spay", "supplier")}[ent]
    if attr == "name":
        return pre[2]
    return {"due": f"{pre[0]}_due"}.get(attr) if attr == "due" else f"{pre[1] if kind == 'pay' else pre[0]}_{attr}"


def classify_type(v):
    w = set(_hnorm(v).split("_")) if pd.notna(v) else set()
    if w & {"expense", "expenses", "exp", "opex", "overhead"}:
        return "expense"
    sup = bool(w & {"supplier", "vendor", "purchase", "purchases", "payable", "bill", "bills", "ap"})
    pay = bool(w & {"payment", "payments", "paid", "receipt", "receipts", "received", "collection", "payout", "settlement", "rcpt", "pay"})
    if pay and (sup or w & {"made", "out", "outgoing", "debit", "dr"}):
        return "sup_pay"
    if pay:
        return "cust_pay"
    if sup:
        return "bill"
    if w & {"sale", "sales", "invoice", "invoices", "inv", "revenue", "ar"}:
        return "sale"
    return None


def link_payments(pay, docs, log, label):
    """Every payment must point to a real invoice/bill. Repairs bad references by party + amount, then oldest-first."""
    pay = pay.copy()
    kf = lambda x: re.sub(r"[^A-Z0-9]", "", str(x).upper())
    dmap = {kf(i): i for i in docs["id"]}
    pay["ref"] = [dmap.get(kf(v)) if pd.notna(v) else None for v in pay["ref"]]
    ok = pay["ref"].notna()
    pay.loc[ok, "party"] = pay.loc[ok, "ref"].map(docs.set_index("id")["party"])
    good, bad = pay[ok], pay[~ok]
    if bad.empty:
        return pay
    paid = good.groupby("ref")["amount"].sum()
    bal = {i: a - float(paid.get(i, 0.0)) for i, a in zip(docs["id"], docs["amount"])}
    by = {p: g for p, g in docs.groupby("party")}
    out, fixed, lost = [], 0, 0.0
    for r in bad.sort_values("date").itertuples():
        g = by.get(r.party)
        if g is None:
            lost += r.amount
            continue
        ids = list(g.assign(_f=g["date"] > r.date).sort_values(["_f", "date"])["id"])
        amt, parts = float(r.amount), []
        ex = next((i for i in ids if abs(bal[i] - amt) <= 1.0), None)
        if ex:
            parts, bal[ex], amt = [(ex, amt)], bal[ex] - amt, 0.0
        else:
            for i in ids:
                if amt <= 1.0:
                    break
                if bal[i] > 1.0:
                    t = min(bal[i], amt)
                    parts.append((i, t))
                    bal[i] -= t
                    amt -= t
        lost += max(amt, 0.0) if amt > 1.0 else 0.0
        fixed += bool(parts)
        for k, (i, t) in enumerate(parts):
            out.append(dict(id=r.id if len(parts) == 1 else f"{r.id}-{k + 1}", ref=i, party=r.party, date=r.date, amount=t))
    log.append(("warning", f"{label}: {len(bad)} payment(s) had a missing/wrong reference; {fixed} re-linked by party + amount / oldest-first; "
                           f"{lost:,.0f} could not be matched and was removed"))
    return pd.concat([good, pd.DataFrame(out, columns=pay.columns)], ignore_index=True)


def normalize_flat(raw, default_terms=30, dedupe_noid=True):
    """One denormalised table -> (5 related tables, cleaning log, column mapping, relationship report)."""
    log = []
    L = lambda lv, tx: log.append((lv, tx))
    df = deep_clean_frame(raw, log)
    fmap, tcol, ignored = {}, None, []
    for c in df.columns:
        f = classify_col(c)
        if f == "type":
            tcol = tcol or c
        elif f is None or f in fmap:
            ignored.append(c)
        else:
            fmap[f] = c
    mapping = pd.DataFrame([(LABELS.get(f, f), c) for f, c in fmap.items()] + ([("Record type", tcol)] if tcol else [])
                           + [("(not used)", c) for c in ignored], columns=["Detected as", "Your column"])

    def pick(d, cands, wide):
        for f in cands:
            if (wide and f in _GENERIC) or f not in fmap:
                continue
            return d[fmap[f]]
        return pd.Series(np.nan, index=d.index, dtype=object)
    extract = lambda d, spec, wide: pd.DataFrame({k: pick(d, v, wide) for k, v in spec.items()}, index=d.index)

    typed = tcol is not None
    if typed:
        kind = df[tcol].map(classify_type)
        if int(kind.isna().sum()):
            L("warning", f"{int(kind.isna().sum())} row(s) removed: record type not recognised")
        parts = {"sales": "sale", "cust_pay": "cust_pay", "bills": "bill", "sup_pay": "sup_pay", "expenses": "expense"}
        raws = {k: extract(df[kind == v], SPEC[k], False) for k, v in parts.items()}
        L("info", "Layout detected: one ledger with a record-type column")
    else:
        raws = {k: extract(df, {**SPEC[k], "due": ("bill_due",)} if k == "bills" else SPEC[k], True) for k in SPEC}
        L("info", "Layout detected: wide table (invoice, payment, supplier and expense columns side by side)")

    T, present = {}, {}
    for k, d in raws.items():                                          # type conversion
        d = d.copy()
        present[k] = d["amount"].notna()
        d["amount"], d["date"] = to_amount(d["amount"]), to_dates(d["date"])
        if "due" in d:
            d["due"] = to_dates(d["due"])
        for c in ("id", "ref"):
            if c in d:
                d[c] = clean_id(d[c])
        for c in ("party", "cat"):
            if c in d:
                d[c] = d[c].map(_txt)
        T[k] = d
    for names, label in ((("sales", "cust_pay"), "Retailers"), (("bills", "sup_pay"), "Suppliers")):
        mp = canon_map(pd.concat([T[n]["party"] for n in names]), log, label)
        for n in names:
            T[n]["party"] = apply_map(T[n]["party"], mp)
    T["expenses"]["cat"] = apply_map(T["expenses"]["cat"], canon_map(T["expenses"]["cat"], log, "Expense categories"))

    # surrogate keys for documents that have no ID (same invoice repeated on many rows = same key)
    for k, pre in (("sales", "AUTO-INV-"), ("bills", "AUTO-BILL-")):
        d = T[k]
        ok = d["date"].notna() & (d["amount"] > 0)
        miss = ok & d["id"].isna()
        if miss.any():
            g = d[miss].groupby(["party", "date", "due", "amount"], dropna=False).ngroup()
            d.loc[miss, "id"] = pre + (g + 1).map("{:05d}".format)
            L("warning", f"{k}: {int(miss.sum())} row(s) had no ID; keys generated automatically ({g.nunique()} distinct documents)")
    if not typed:                                                      # payments inherit the key of the document on the same row
        for pk, dk in (("cust_pay", "sales"), ("sup_pay", "bills")):
            T[pk]["ref"] = T[pk]["ref"].fillna(T[dk]["id"])
            T[pk]["party"] = T[pk]["party"].fillna(T[dk]["party"])

    for k in T:                                                        # drop unusable rows, report real losses
        d = T[k]
        bad_amt = present[k] & (d["amount"].isna() | (d["amount"] <= 0))
        bad_dt = d["amount"].notna() & (d["amount"] > 0) & d["date"].isna()
        if int(bad_amt.sum()):
            L("warning", f"{FILES[k]}: {int(bad_amt.sum())} row(s) removed (amount zero, negative or unreadable)")
        if int(bad_dt.sum()):
            L("warning", f"{FILES[k]}: {int(bad_dt.sum())} row(s) removed (date unreadable)")
        T[k] = d[d["amount"].notna() & (d["amount"] > 0) & d["date"].notna()].copy()

    for k in ("sales", "bills"):                                       # documents: collapse join repeats, fix due dates
        d = T[k]
        dup = d.duplicated("id", keep="first")
        if dup.any():
            conflict = int((d.groupby("id")["amount"].nunique() > 1).sum())
            L("info", f"{k}: {int(dup.sum())} repeated document row(s) collapsed")
            if conflict:
                L("warning", f"{k}: {conflict} ID(s) appear with different amounts; first occurrence kept")
        d = d[~dup].copy()
        nd = int(d["due"].isna().sum())
        if nd:
            L("warning", f"{k}: {nd} missing due date(s) set to date + {default_terms} days")
        d["due"] = d["due"].fillna(d["date"] + pd.Timedelta(days=default_terms))
        sw = int((d["due"] < d["date"]).sum())
        if sw:
            L("warning", f"{k}: {sw} due date(s) earlier than the document date set to the document date")
        d["due"] = d["due"].where(d["due"] >= d["date"], d["date"])
        d["party"] = d["party"].fillna("Unknown " + ("retailer" if k == "sales" else "supplier"))
        T[k] = d

    for k, dk, pre in (("cust_pay", "sales", "AUTO-RCP-"), ("sup_pay", "bills", "AUTO-SPY-")):
        d = T[k]
        n = len(d)
        d = d.drop_duplicates(["id", "ref", "date", "amount"]) if d["id"].notna().any() else d
        noid = d["id"].isna()
        if dedupe_noid and noid.any():
            d = pd.concat([d[~noid], d[noid].drop_duplicates(["ref", "party", "date", "amount"])])
        if n - len(d):
            L("info", f"{k}: {n - len(d)} repeated payment row(s) caused by joins collapsed")
        clash = d["id"].notna() & d.duplicated("id", keep=False) & d.duplicated(["id", "ref", "date", "amount"], keep=False).eq(False)
        d.loc[clash, "id"] = d.loc[clash, "id"] + "-" + (d[clash].groupby("id").cumcount() + 1).astype(str)
        d = d.reset_index(drop=True)
        d.loc[d["id"].isna(), "id"] = [f"{pre}{i + 1:05d}" for i in range(int(d["id"].isna().sum()))]
        T[k] = link_payments(d, T[dk], log, k) if len(T[dk]) else d.iloc[0:0]

    d = T["expenses"]
    n = len(d)
    noid = d["id"].isna()
    if dedupe_noid and noid.any():
        d = pd.concat([d[~noid], d[noid].drop_duplicates(["cat", "date", "amount"])])
        if n - len(d):
            L("info", f"expenses: {n - len(d)} repeated expense row(s) collapsed")
    d = d.drop_duplicates("id").reset_index(drop=True) if d["id"].notna().any() else d.reset_index(drop=True)
    d.loc[d["id"].isna(), "id"] = [f"AUTO-EXP-{i + 1:05d}" for i in range(int(d["id"].isna().sum()))]
    d["cat"] = d["cat"].fillna("Miscellaneous")
    T["expenses"] = d

    out = {"sales": T["sales"].rename(columns={"id": "invoice_id", "party": "retailer", "date": "invoice_date", "due": "due_date"})[SCHEMAS["sales"]["cols"]],
           "cust_pay": T["cust_pay"].rename(columns={"id": "payment_id", "ref": "invoice_id", "party": "retailer", "date": "payment_date"})[SCHEMAS["cust_pay"]["cols"]],
           "bills": T["bills"].rename(columns={"id": "bill_id", "party": "supplier", "date": "bill_date", "due": "due_date"})[SCHEMAS["bills"]["cols"]],
           "sup_pay": T["sup_pay"].rename(columns={"id": "payment_id", "ref": "bill_id", "party": "supplier", "date": "payment_date"})[SCHEMAS["sup_pay"]["cols"]],
           "expenses": T["expenses"].rename(columns={"id": "expense_id", "cat": "category"})[SCHEMAS["expenses"]["cols"]]}
    for k in ("sales", "bills"):                                       # outlier watch (flag only, never deleted)
        a = out[k]["amount"]
        if len(a) > 8:
            q1, q3 = a.quantile(.25), a.quantile(.75)
            o = int((a > q3 + 6 * (q3 - q1)).sum())
            if o:
                L("warning", f"{FILES[k]}: {o} unusually large amount(s) flagged for review (kept)")
    for k, d in out.items():
        L("success", f"{FILES[k]}: {len(d):,} clean rows")
    return out, log, mapping, relation_report(out)


def relation_report(t):
    rows = []

    def rel(name, parent, pk, child, fk, extra=None):
        pr, ch = t[parent], t[child]
        ok = ch[fk].isin(pr[pk]) if len(ch) else pd.Series(dtype=bool)
        rows.append({"Relationship (parent key -> child key)": name, "Parent rows": len(pr), "Child rows": len(ch),
                     "Linked %": 100.0 * ok.mean() if len(ok) else 100.0})
    rel("sales_invoices.invoice_id -> customer_payments.invoice_id", "sales", "invoice_id", "cust_pay", "invoice_id")
    rel("supplier_bills.bill_id -> supplier_payments.bill_id", "bills", "bill_id", "sup_pay", "bill_id")
    for ch, pa, key, nm, label in (("cust_pay", "sales", "invoice_id", "retailer", "Retailer name matches invoice"),
                                   ("sup_pay", "bills", "bill_id", "supplier", "Supplier name matches bill")):
        m = t[ch].merge(t[pa][[key, nm]], on=key, how="left", suffixes=("", "_p"))
        rows.append({"Relationship (parent key -> child key)": label, "Parent rows": len(t[pa]), "Child rows": len(m),
                     "Linked %": 100.0 * (m[nm] == m[nm + "_p"]).mean() if len(m) else 100.0})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Cleaning and normalising your combined file...")
def normalize_cached(raw, default_terms, dedupe_noid):
    return normalize_flat(raw, default_terms, dedupe_noid)


def tables_zip(t):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, fn in FILES.items():
            z.writestr(fn, t[k].to_csv(index=False, date_format="%Y-%m-%d"))
    return buf.getvalue()


st.set_page_config(page_title="CashFlow AI", layout="wide")

pio.templates["cf"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#0b1220", size=12),
    title=dict(font=dict(size=15, color="#0b1220")), legend=dict(font=dict(size=12)),
    hoverlabel=dict(font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12)),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    xaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    yaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    colorway=["#5b3df5", "#ffb020", "#12b886", "#ff4d6d", "#3d5a80", "#8a5cff"]))
pio.templates.default = "cf"
_plotly_chart = st.plotly_chart
def _pc(fig, *a, **k):
    k.setdefault("theme", None)          # keep our own chart styling
    return _plotly_chart(fig, *a, **k)
st.plotly_chart = _pc

# ---- UI theme
pio.templates["cf"].layout.margin = dict(l=8, r=8, t=36, b=8)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Source+Sans+3:wght@400;600;700&display=swap');
.stApp { background:#eef3f2; color:#102a2e; font-family:'Source Sans 3',sans-serif; }
.block-container { padding:2.6rem 1rem 1.5rem !important; max-width:1500px; }
.stApp h1,.stApp h2,.stApp h3 { font-family:Sora,sans-serif; color:#102a2e; }
.stApp h1 { font-size:1.9rem; padding:0; }
section[data-testid="stSidebar"] { background:#102a2e; }
section[data-testid="stSidebar"] :is(h2,h3,label,p) { color:#eef3f2 !important; }
section[data-testid="stSidebar"] input { color:#102a2e; background:#fff; }
button[data-baseweb="tab"][aria-selected="true"] p { color:#0f766e; font-weight:700; }
div[data-baseweb="tab-highlight"] { background:#e9a100; }
div[data-testid="stMetric"],div[data-testid="stExpander"],div[data-testid="stPlotlyChart"] { background:#fff; border-radius:10px; }
div[data-testid="stMetric"] { padding:10px 14px; }
.stButton>button,.stDownloadButton>button { background:#0f766e; border:0; border-radius:6px; }
.stApp .stButton>button p,.stApp .stDownloadButton>button p { color:#fff !important; font-weight:700; }
.stButton>button:disabled { background:#a7bcb9; }
.hero,.callout { background:#fff; border-radius:10px; padding:12px 16px; margin:4px 0 10px; }
.callout { display:flex; gap:12px; border-left:5px solid #0f766e; }
.callout.warn { border-left-color:#e9a100; } .callout.danger { border-left-color:#e4572e; }
.c-title { font-weight:700; } .c-ico { font-weight:700; color:#0f766e; }
.tbl-wrap { max-height:380px; overflow:auto; background:#fff; border-radius:10px; margin:4px 0 12px; }
.tbl-wrap table { width:100%; border-collapse:collapse; color:#102a2e; }
.tbl-wrap th { position:sticky; top:0; background:#102a2e; color:#fff; text-align:left; padding:8px 12px; white-space:nowrap; }
.tbl-wrap td { padding:6px 12px; border-bottom:1px solid #e6eeed; }
.bdg { padding:1px 10px; border-radius:10px; font-weight:700; background:#e6eeed; }
.b-High,.b-Pressure { background:#fbd5ca; } .b-Medium { background:#fae7ad; } .b-Low,.b-Relief { background:#cdebe3; }
</style>
""", unsafe_allow_html=True)

# ---- default values for the sidebar widgets
for k, v in {"biz_name": "My Distributor", "currency": "PKR", "opening_cash": 0.0, "min_cash": 0.0,
             "asof": date.today(), "include_new": True, "synthetic": False, "sample": None,
             "chat": [], "insights": "", "confirmed": False, "known_df": empty_known()}.items():
    st.session_state.setdefault(k, v)

# ---- sidebar: workspace
with st.sidebar:
    st.header("Workspace")
    st.text_input("Business name", key="biz_name")
    st.text_input("Currency", key="currency")
    st.number_input("Opening cash balance", key="opening_cash", step=100000.0, format="%.0f")
    st.number_input("Minimum cash threshold", key="min_cash", min_value=0.0, step=100000.0, format="%.0f")
    st.date_input("As-of date (opening cash is the balance on this date)", key="asof")
    st.divider()
    try:
        has_secret = bool(st.secrets["GROQ_API_KEY"])
    except Exception:
        has_secret = False
    if has_secret:
        st.caption("Groq API key loaded from secrets.")
    else:
        st.text_input("Groq API key (fallback)", type="password", key="sidebar_key")
    st.caption("Single-user MVP. " + DISCLAIMER)

st.title("CashFlow AI")
st.markdown("<p style='text-align:center; font-size:1.15rem'>Know when your money will arrive, when your payments are due, "
            "and when your business may run short of cash.</p>", unsafe_allow_html=True)
if st.session_state["synthetic"]:
    st.warning("SYNTHETIC DATA: everything shown comes from a fictional demo distributor. "
               "It is NOT real and says nothing about real-world performance.")

def confirm_upload():
    st.session_state["confirmed"] = True


if st.session_state["confirmed"]:
    tab_dash, tab_rec, tab_pay, tab_fc, tab_act, tab_mac, tab_ai, tab_rep, tab_data = st.tabs(
        ["Dashboard", "Receivables", "Payables", "Forecast", "Action plan", "Macro & News", "AI Assistant", "Report", "Data"])
    holder = tab_data
else:
    holder = st.container()

# ---------------------------------------------------------------- DATA
data, msgs = {}, []
with holder:
    if not st.session_state["confirmed"]:
        st.markdown('<div class="hero"><b>1.</b> Upload the five files &nbsp;&rsaquo;&nbsp; <b>2.</b> Press OK '
                    '&nbsp;&rsaquo;&nbsp; <b>3.</b> Your dashboard opens automatically</div>', unsafe_allow_html=True)
    st.subheader("Upload your data")
    mode = st.radio("Data source", ["Five separate files", "One combined file (auto-normalize)", "ERP export (Tally, QuickBooks, Odoo)"], horizontal=True,
                    key="load_mode", label_visibility="collapsed")
    if mode == "Five separate files":
        st.write("Upload five CSV or Excel (.xlsx) files. Use column names exactly as shown; dates as YYYY-MM-DD.")
        for key, sch in SCHEMAS.items():
            f = st.file_uploader(f"{sch['label']}: {', '.join(sch['cols'])}", type=["csv", "xlsx"], key=f"up_{key}")
            if f is not None:
                try:
                    raw = pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
                except Exception as e:
                    msgs.append(("error", f"{sch['label']}: the file could not be read ({e})."))
                    continue
                raw, cl = deep_clean_table(key, raw)
                df, mm = clean_table(key, raw)
                msgs += cl + mm
                if df is not None:
                    data[key] = df
    else:
        st.write("Upload ONE table that mixes everything (invoice, payment, supplier and expense columns together, or a ledger with a 'type' column). "
                 "The app detects the columns, cleans them, splits the data into the five related tables and links them with keys.")
        c1, c2 = st.columns(2)
        terms = c1.number_input("Default credit days when a due date is missing", min_value=0, max_value=365, value=30, key="flat_terms")
        dd = c2.checkbox("Collapse repeated rows caused by joins", value=True, key="flat_dedupe")
        raw = None
        if mode.startswith("ERP"):
            erp = st.selectbox("Which system did you export from?", list(ERP_PRESETS), key="erp_name")
            st.caption("Export the day book or transaction list from your ERP as CSV or Excel and upload it (several files are fine). "
                       "Column names are matched to known export layouts. Tally payment vouchers to expense ledgers are not separated: also upload an expenses export if you have one. "
                       "If a column is not detected, choose the last option or send me a sample.")
            fs = st.file_uploader("ERP export files (CSV or Excel)", type=["csv", "xlsx"], accept_multiple_files=True, key="up_erp")
            if fs:
                try:
                    raw = erp_prepare(fs, erp)
                except Exception as e:
                    msgs.append(("error", f"The ERP export could not be read ({e})."))
        else:
            f = st.file_uploader("Combined file (CSV or Excel)", type=["csv", "xlsx"], key="up_flat")
            if f is not None:
                try:
                    if f.name.lower().endswith(".csv"):
                        raw = pd.read_csv(f, dtype=str, keep_default_na=False)
                    else:
                        xl = pd.ExcelFile(f)
                        sheet = st.selectbox("Sheet", xl.sheet_names, key="flat_sheet") if len(xl.sheet_names) > 1 else xl.sheet_names[0]
                        raw = xl.parse(sheet, dtype=object)
                except Exception as e:
                    msgs.append(("error", f"The combined file could not be read ({e})."))
        if raw is not None:
                tables, nlog, mapping, rel = normalize_cached(raw, int(terms), bool(dd))
                msgs += [(lv, tx) for lv, tx in nlog if lv == "warning"]
                for key in SCHEMAS:
                    if len(tables[key]):
                        df, mm = clean_table(key, tables[key])
                        msgs += mm
                        if df is not None:
                            data[key] = df
                    else:
                        msgs.append(("error", f"{SCHEMAS[key]['label']}: no usable rows were found in the combined file."))
                with st.expander("Detected columns, cleaning report and table relationships", expanded=False):
                    st.markdown("**Detected columns**")
                    show(mapping)
                    st.markdown("**Cleaning report**")
                    show(pd.DataFrame(nlog, columns=["Level", "What was done"]))
                    st.markdown("**How the five tables are connected**")
                    st.caption("Retailers -> Sales invoices (invoice_id) -> Customer payments  |  Suppliers -> Supplier bills (bill_id) -> Supplier payments  |  Operating expenses (category)")
                    show(rel, dec1=["Linked %"])
                    pv = st.selectbox("Preview a table", [SCHEMAS[k]["label"] for k in SCHEMAS], key="flat_prev")
                    show(tables[[k for k in SCHEMAS if SCHEMAS[k]["label"] == pv][0]].head(100), money=["amount"])
                st.download_button("Download the 5 normalized files (ZIP)", tables_zip(tables), file_name="normalized_tables.zip",
                                   mime="application/zip", key="dl_norm")
    msgs += cross_checks(data)
    for level, text in msgs:
        {"error": st.error, "warning": st.warning, "success": st.success, "info": st.info}[level](text)
    ready = all(k in data for k in SCHEMAS)
    if not st.session_state["confirmed"]:
        st.button("OK - Build my dashboard", on_click=confirm_upload, disabled=not ready)
        if not ready:
            st.caption(f"{len(data)} of 5 files loaded. The OK button turns on when all five are valid.")

if not st.session_state["confirmed"]:
    st.stop()
if not ready:
    for t in (tab_dash, tab_rec, tab_pay, tab_fc, tab_act, tab_mac, tab_ai, tab_rep):
        with t:
            st.info("Please upload all five valid files in the Data tab to see results.")
    st.stop()

# ---------------------------------------------------------------- CALCULATE EVERYTHING ONCE
try:
    opening, threshold = float(st.session_state["opening_cash"]), float(st.session_state["min_cash"])
    cur, biz = st.session_state["currency"], st.session_state["biz_name"]
    m = prepare(data, st.session_state["asof"])
    ml = ml_engine(data, st.session_state["asof"], opening, threshold, st.session_state["known_df"])
    fc, dd = ml["fc"], ml["dd"]
    mc = get_macro()
    stress, cpi_u = macro_stress(mc, float(st.session_state.get("cpi_override", 0.0)))
    extra = (f"[Macro Pakistan] CPI inflation {cpi_u if cpi_u is not None else 'n/a'}%; GDP growth {mc['gdp']}%; PKR change vs prior year {mc['dep']}%; "
             f"USD/PKR {mc['usd']}; news pressure share {mc['neg_share']:.0f}%; macro stress score {stress * 100:.0f}%.\n"
             + "[Recent Pakistan headlines]\n" + "\n".join(f"{x['Source']}: {x['Headline']} ({x['Signal']})" for x in mc["news"][:12]))
    ageing = (m["inv"][m["inv"]["is_open"]].groupby("bucket", observed=False)["balance"].agg(["sum", "count"])
              .reset_index().rename(columns={"bucket": "Days overdue", "sum": "Outstanding", "count": "Invoices"}))
    act = plan_actions(m, fc, ml["path"], threshold, cur)
    extra += "\n" + act["text"]
    ctx = dict(act=act, m=m, fc=fc, dd=dd, ageing=ageing, opening=opening, threshold=threshold, cur=cur, biz=biz,
               synthetic=st.session_state["synthetic"], ml=ml, mc=mc, stress=stress, cpi_u=cpi_u, extra=extra)
except Exception as e:
    st.error(f"The data could not be processed: {e}")
    st.stop()

if m["ignored"]:
    st.info(f"{m['ignored']} record(s) dated after the as-of date were ignored.")
n_short = int(fc["Shortage?"].sum())
low_i = int(fc["Closing cash"].idxmin())
report_bytes = build_report(ctx)
with st.sidebar:
    st.divider()
    st.download_button("Generate report", data=report_bytes, file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="side_report")

# ---------------------------------------------------------------- DASHBOARD
with tab_dash:
    components.html(dash_html(ctx), height=1400, scrolling=True)
    with st.expander("AI summary for the owner (Groq)"):
        if st.button("Generate AI insights"):
            key = get_api_key()
            if not key:
                st.warning("Add your Groq API key in the sidebar (or in Streamlit secrets) first.")
            else:
                with st.spinner("Writing summary..."):
                    st.session_state["insights"] = ask_groq(
                        SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx),
                        [{"role": "user", "content": "Write a short summary for the business owner: (1) cash position and the lowest point in the 13-week forecast, "
                                                     "(2) receivables and overdue amounts, (3) retailers to follow up, (4) supplier payments to watch, "
                                                     "(5) model accuracy and macro risks. Max 180 words."}], key)
        if st.session_state["insights"]:
            st.markdown(st.session_state["insights"])

# ---------------------------------------------------------------- RECEIVABLES
with tab_rec:
    r = m["rec"]
    st.subheader("Receivables")
    c = st.columns(4)
    c[0].metric("Total outstanding", money(r["outstanding"]))
    c[1].metric("Current (not yet due)", money(r["current"]))
    c[2].metric("Overdue", money(r["overdue"]))
    c[3].metric("Invoices with partial payment", int(((m["inv"]["paid"] > 0) & m["inv"]["is_open"]).sum()))
    callout("info", "Reconciliation check",
            f"Invoiced <b>{money(r['total'])}</b> &minus; Received <b>{money(r['paid'])}</b> + Overpayments <b>{money(r['overpaid'])}</b> "
            f"= Outstanding <b>{money(r['total'] - r['paid'] + r['overpaid'])}</b> (system total: <b>{money(r['outstanding'])}</b>). "
            f"Partial payments reduce the invoice balance; unmatched payments are excluded.")
    st.markdown("**Invoice ageing (days past due date)**")
    left, right = st.columns([1, 2])
    with left:
        show(ageing, money=["Outstanding"])
    with right:
        fig = go.Figure(go.Bar(x=ageing["Days overdue"], y=ageing["Outstanding"], marker_color="#0f766e"))
        fig.update_layout(height=300, margin=dict(l=56, r=10, t=10, b=30))
        st.plotly_chart(fig, key="rec_ageing_chart")
    st.markdown("**Retailer-wise balances**")
    show(m["ret_bal"], money=["Invoiced", "Paid", "Outstanding", "Overdue"])
    st.markdown("**Open invoices**")
    show(inv_view(m["open_inv"].sort_values("due_date")), money=["Invoice amount", "Paid so far", "Balance"])

# ---------------------------------------------------------------- PAYABLES
with tab_pay:
    p = m["pay"]
    st.subheader("Payables")
    st.caption("This tool only shows what is due. It never makes payments.")
    c = st.columns(3)
    c[0].metric("Total outstanding", money(p["outstanding"]))
    c[1].metric("Overdue bills", money(p["overdue"]))
    c[2].metric("Not yet due", money(p["current"]))
    st.markdown("**Supplier-wise balances**")
    show(m["sup_bal"], money=["Billed", "Paid", "Outstanding", "Overdue"])
    st.markdown("**Overdue bills**")
    od = m["open_bills"][m["open_bills"]["days_overdue"] > 0].sort_values("days_overdue", ascending=False)
    show(bill_view(od), money=["Bill amount", "Paid so far", "Balance"])
    st.markdown("**Upcoming due dates**")
    up = m["open_bills"][m["open_bills"]["days_overdue"] == 0].sort_values("due_date")
    show(bill_view(up), money=["Bill amount", "Paid so far", "Balance"])
    st.markdown("**Weekly expected cash going out (suppliers + expenses, from the ML forecast)**")
    wk = fc[["Week", "Total outflows"]].rename(columns={"Total outflows": "Total"}).copy()
    show(wk, money=["Total"])
    fig = go.Figure(go.Bar(x=wk["Week"], y=wk["Total"], marker_color="#d9534f"))
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, key="pay_weekly_chart")

# ---------------------------------------------------------------- FORECAST
with tab_fc:
    st.subheader("Cash forecast: next 13 weeks and 28 days")
    lvl, why = trust_level(ml)
    callout({"High": "ok", "Medium": "warn", "Low": "danger"}[lvl], f"How much can you trust this forecast? {lvl}", "<br>".join(why))
    worst = fc.loc[low_i]
    callout("warn" if n_short else "info", "In simple words",
            f"Cash is expected to be lowest at <b>{money(worst['Closing cash'])}</b> in <b>{worst['Week']}</b> (week starting {worst['Week start']:%d %b}). "
            + (f"It is below your minimum of <b>{money(threshold)}</b> in <b>{n_short}</b> of 13 weeks. See the Action plan tab." if n_short else
               f"It stays above your minimum of <b>{money(threshold)}</b> in all 13 weeks.") + f" After 28 days: <b>{money(dd['Closing cash'].iloc[-1])}</b>.")
    k = st.columns(4)
    k[0].metric("Model", ml["best"])
    k[1].metric("Accuracy: model vs simple average", "n/a" if ml["acc"] is None else f"{ml['acc']:.0f}% vs {ml['naive_acc']:.0f}%")
    k[2].metric("80% range held", "n/a" if ml["coverage"] is None else f"{ml['coverage']:.0f}% of tests")
    k[3].metric("Weeks below minimum", f"{n_short} of 13")
    st.caption("Accuracy 85% means: in back-tests, weekly money in and out were on average within about 15% of what really happened. "
               "'Simple average' is the plain guess 'next weeks look like the last 4 weeks'. The model is only useful if it beats it. "
               "Back-tests cover 4 weeks ahead; weeks 5 to 13 cannot be tested with this much history.")
    with st.expander("Add payments or receipts you already know about (one-offs only)"):
        st.caption("Examples: a stock order on 15 Jan, a loan instalment, advance tax. Do not add regular salary or rent: the model already learns those. "
                   "These items are added directly to the forecast; the model does not change them.")
        ed = st.data_editor(st.session_state["known_df"], num_rows="dynamic", hide_index=True, key="known_editor", column_config={
            "Date": st.column_config.DateColumn("Date", format="DD MMM YYYY"), "Description": st.column_config.TextColumn("What is it?"),
            "Type": st.column_config.SelectboxColumn("Type", options=["Money out", "Money in"], default="Money out"),
            "Amount": st.column_config.NumberColumn("Amount", min_value=0.0, format="%.0f")})
        if ed.astype(str).values.tolist() != st.session_state["known_df"].astype(str).values.tolist():
            st.session_state["known_df"] = ed.reset_index(drop=True)
            st.session_state.pop("known_editor", None)
            st.rerun()
    path = ml["path"]
    st.markdown("**Next 13 weeks**")
    a, b = st.columns(2)
    a.plotly_chart(cash_fig(path["Week"], path["Closing"], path["P10"], path["P90"], threshold), key="fc_w_cash")
    b.plotly_chart(flow_fig(path["Week"], path["Inflow"], path["Outflow"]), key="fc_w_flow")
    st.markdown("**Next 28 days**")
    a, b = st.columns(2)
    xd = dd["Date"].dt.strftime("%d %b")
    a.plotly_chart(cash_fig(xd, dd["Closing cash"], dd["P10"], dd["P90"], threshold), key="fc_d_cash")
    b.plotly_chart(flow_fig(xd, dd["Inflows"], dd["Outflows"]), key="fc_d_flow")
    st.markdown("**Why is a week high or low?**")
    wsel = st.selectbox("Week", list(range(1, 14)), index=low_i, format_func=lambda w: f"W{w} (starts {fc.loc[w - 1, 'Week start']:%d %b})", key="exp_week")
    g = ml["explain"][ml["explain"]["Week"] == wsel]
    top = g[g["Flow"] == "Money out"].sort_values("Effect", key=abs, ascending=False).iloc[0]
    st.write(f"In W{wsel} the model expects **{money(path.loc[wsel - 1, 'Outflow'])}** going out. The biggest reason: **{top['Driver'].lower()}** "
             f"({'adds' if top['Effect'] >= 0 else 'removes'} about {money(abs(top['Effect']))} compared with a typical week).")
    show(g.pivot(index="Driver", columns="Flow", values="Effect").reset_index(), money=["Money in", "Money out"])
    st.caption("These are approximate: each driver is switched to its typical value and the change in the forecast is measured.")
    with st.expander("Forecast tables, accuracy and back-test detail"):
        show(path.rename(columns={"Chance": "Chance below minimum %"}), money=["Inflow", "Outflow", "Net", "Closing", "P10", "P90"], dec1=["Chance below minimum %"])
        show(dd, money=["Inflows", "Outflows", "Net", "Closing cash", "P10", "P90"], dec1=["Chance %"])
        show(ml["tbl"], dec1=["Accuracy %", "Simple average %", "Inflow error %", "Outflow error %"])
        if len(ml["detail"]):
            show(ml["detail"].drop(columns=["naive_in", "naive_out"]), money=["pred_in", "act_in", "pred_out", "act_out"])

# ---------------------------------------------------------------- ACTION PLAN
with tab_act:
    st.subheader("Action plan")
    st.caption("Steps worked out from the forecast and your open invoices and bills. This tool never sends money or messages by itself.")
    if act["need"] > 0:
        callout("danger", "Cash to arrange",
                f"By the week starting <b>{act['first']:%d %b %Y}</b> you need to arrange at least <b>{money(act['need'])}</b> to stay above your minimum cash. "
                f"In a bad case (low end of the range) it is <b>{money(act['safe'])}</b>.")
    else:
        callout("warn" if act["safe"] > 0 else "ok", "No cash gap expected",
                f"Lowest expected cash is <b>{money(float(fc['Closing cash'].min()))}</b>, above your minimum. "
                + (f"In a bad case you could be short by <b>{money(act['safe'])}</b>, so keep a buffer." if act["safe"] > 0 else ""))
    st.markdown("**1. Delay these supplier bills (only if the supplier agrees)**")
    if act["need"] <= 0:
        st.caption("Not needed right now.")
    elif len(act["defer"]):
        show(act["defer"], money=["Amount"])
        st.caption(f"These bills free {money(act['covered'])} of the {money(act['need'])} needed. "
                   + ("" if act["recovers"] else "Cash does not recover within 13 weeks, so delaying alone will not solve it; plan funding or faster collection. ")
                   + "Late payment may cost goodwill or penalties.")
    else:
        st.info("No open supplier bill falls due before the shortage week.")
    st.markdown("**2. Collect from these retailers first**")
    co = act["collect"]
    if len(co):
        show(co.head(10), money=["Overdue", "Cash if collected (running total)"], dec1=["Shortfall covered %", "Usually pays (days late)"])
    else:
        st.success("No overdue invoices.")
    st.markdown("**3. Send a payment reminder**")
    if len(co):
        c1, c2, c3 = st.columns(3)
        who = c1.selectbox("Retailer", co["Retailer"].tolist(), key="rem_who")
        lang = c2.selectbox("Language", ["Roman Urdu", "Urdu", "English"], key="rem_lang")
        tone = c3.selectbox("Tone", ["Polite", "Firm"], key="rem_tone")
        use_ai = st.checkbox("Let AI polish the wording (uses your Groq key)", key="rem_ai")
        txt = st.text_area("Message (edit before sending)", reminder_text(m, who, lang, tone, cur, biz, get_api_key() if use_ai else None),
                           height=220, key=f"rem_{who}_{lang}_{tone}_{use_ai}")
        url = "https://wa.me/?text=" + urllib.parse.quote(txt)
        st.link_button("Open in WhatsApp", url) if hasattr(st, "link_button") else st.markdown(f"[Open in WhatsApp]({url})")

# ---------------------------------------------------------------- MACRO & NEWS
with tab_mac:
    st.subheader("Pakistan economy and news signals")
    k = st.columns(5)
    k[0].metric("Inflation (CPI)", "n/a" if cpi_u is None else f"{cpi_u:.1f}%", mc["cpi_yr"] or None, delta_color="off")
    k[1].metric("GDP growth", "n/a" if mc["gdp"] is None else f"{mc['gdp']:.1f}%", mc["gdp_yr"] or None, delta_color="off")
    k[2].metric("PKR vs last year", "n/a" if mc["dep"] is None else f"{mc['dep']:.1f}%")
    k[3].metric("USD / PKR", "n/a" if mc["usd"] is None else f"{mc['usd']:,.1f}")
    k[4].metric("News pressure", f"{mc['neg_share']:.0f}%")
    callout("info", "Macro stress score", f"Stress score <b>{stress * 100:.0f}%</b> (40% inflation, 30% PKR weakness, 30% news). It is shown on the dashboard for context; the forecast itself comes only from the machine-learning model.")
    st.number_input("Override inflation % with the latest PBS monthly CPI (0 = use World Bank)", min_value=0.0, step=0.5, key="cpi_override")
    if mc["news"]:
        show(pd.DataFrame(mc["news"])[["Source", "Headline", "Signal"]].rename(columns={"Signal": "Risk signal"}))
    for note in mc["notes"]:
        st.caption(note)
    st.caption("Sources: World Bank open data (inflation, GDP, exchange rate), open.er-api.com (USD/PKR), RSS headlines from Dawn, Business Recorder and Express Tribune. "
               "PBS weekly price index and SBP policy rate have no free live feed, so check pbs.gov.pk and sbp.org.pk and use the override above.")

# ---------------------------------------------------------------- AI ASSISTANT
with tab_ai:
    st.subheader("Ask about your cash flow")
    st.caption("The assistant only sees the calculated results (never raw transactions) and cannot execute payments. "
               "Try: 'Why is cash low in week 5?', 'Which retailers pay late?', 'Which supplier bills are due soon?', 'What if collections drop 20%?'")
    key = get_api_key()
    if not key:
        st.info("Add your Groq API key in the sidebar (or in Streamlit secrets) to use the assistant.")
    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    q = st.chat_input("Ask a question about your cash position, retailers or suppliers")
    if q and key:
        st.session_state["chat"].append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ans = ask_groq(SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx), st.session_state["chat"][-6:], key)
            st.write(ans)
        st.session_state["chat"].append({"role": "assistant", "content": ans})

# ---------------------------------------------------------------- REPORT
with tab_rep:
    st.subheader("Excel report")
    st.write("Sheets: Summary, Forecast 13 weeks, Forecast 28 days, Accuracy, Backtest detail, Receivables, Retailer Balances, Payables, Supplier Balances, Macro news.")
    if st.session_state["synthetic"]:
        st.warning("The report will be based on SYNTHETIC data. Do not present it as real performance.")
    st.download_button("Download Excel report", data=report_bytes,
                       file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
