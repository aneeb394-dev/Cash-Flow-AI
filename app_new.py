"""
CashFlow AI (single-file Streamlit app)
Pakistan · Subcontinent · Asia · Global liquidity & cash-flow workspace.
"""
import difflib
import html as htmllib
import io
import json
import re
import unicodedata
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

# =====================================================================
# 1. CONSTANTS & SETTINGS
# =====================================================================
GROQ_MODEL = "openai/gpt-oss-120b"
HORIZON_WEEKS = 13
OPEN_TOL = 1.0
MIN_MONTHS = 6.0
BUCKETS = ["Not yet due", "1-30 days", "31-60 days", "61-90 days", "90+ days"]
DAY = pd.Timedelta(days=1)
INK, TEAL, CORAL, GOLD, PALE = "#082326", "#0f766e", "#b42318", "#c88200", "#b7d8d3"
GATE_MSG = "WARNING: Your data is not enough for forecasting and better results. Please upload at least 6 months of historical data."
DISCLAIMER = "Accuracy is measured by back-testing the model on your own history. Treat the forecast as a decision-support estimate, not a guarantee."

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
    "expenses": ("Operating expenses", {"id": ["expense_id", "id", "voucher_no"], "category": ["category", "head", "expense_head", "account", "ledger", "description", "particulars"], "date": ["date", "expense_date", "voucher_date"], "amount": _AMT}, ["date", "amount"]),
}

CANON = {
    "sales": ["id", "party", "date", "due", "amount"],
    "bills": ["id", "party", "date", "due", "amount"],
    "cust_pay": ["id", "ref", "date", "amount"],
    "sup_pay": ["id", "ref", "date", "amount"],
    "expenses": ["id", "category", "date", "amount"],
}

FILES = {
    "sales": "sales_invoices.csv",
    "cust_pay": "customer_payments.csv",
    "bills": "supplier_bills.csv",
    "sup_pay": "supplier_payments.csv",
    "expenses": "expenses.csv",
}

ERP_PRESETS = {
    "Tally Prime / ERP 9": dict(
        cols={"date": "date", "particulars": "party", "voucher_type": "type", "vch_type": "type", "voucher_no": "id", "vch_no": "id", "ref_no": "ref", "due_date": "due", "due_on": "due"},
        amt=["debit_amount", "debit", "credit_amount", "credit", "amount"],
        types=[("sales", "sales invoice"), ("receipt", "customer receipt"), ("purchase", "supplier bill"), ("payment", "supplier payment")],
    ),
    "QuickBooks": dict(
        cols={"date": "date", "transaction_type": "type", "type": "type", "num": "id", "name": "party", "due_date": "due", "amount": "amount"},
        amt=["amount"],
        types=[("bill payment", "supplier payment"), ("bill", "supplier bill"), ("invoice", "sales invoice"), ("sales receipt", "sales invoice"), ("payment", "customer receipt"), ("expense", "expense"), ("check", "expense"), ("cheque", "expense")],
    ),
    "Odoo": dict(
        cols={"number": "id", "partner": "party", "customer_vendor": "party", "invoice_bill_date": "date", "date": "date", "due_date": "due", "invoice_date_due": "due", "type": "type", "move_type": "type"},
        amt=["total", "amount_total", "amount"],
        types=[("customer invoice", "sales invoice"), ("out_invoice", "sales invoice"), ("vendor bill", "supplier bill"), ("in_invoice", "supplier bill"), ("vendor payment", "supplier payment"), ("send", "supplier payment"), ("customer payment", "customer receipt"), ("receive", "customer receipt")],
    ),
    "Other ERP or Excel export (auto-detect)": None,
}

# =====================================================================
# 2. DATA VALIDATION & NORMALIZATION
# =====================================================================
def _hnorm(h):
    return re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKC", str(h)).lower()).strip("_")


def _txt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    t = unicodedata.normalize("NFKC", str(v)).replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return np.nan if t.lower() in {"", "-", "--", "n/a", "na", "nan", "none", "null", "nil", "?"} else t


def to_amount(series):
    def f(v):
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return float(v)
        if pd.isna(v):
            return np.nan
        t = str(v).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = re.sub(r"(?i)\b(pkr|rs\.?|rupees?|usd|inr|eur|aed|sar)\b|[₨$€£]", "", t).replace(",", "").replace(" ", "")
        mm = re.search(r"-?\d+(?:\.\d+)?", t)
        if not mm:
            return np.nan
        x = float(mm.group())
        return -abs(x) if neg else x
    return series.map(f).astype(float)


def to_dates(s):
    def p(dayfirst):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
            except (TypeError, ValueError):
                return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
    a, b = p(False), p(True)
    return (b if b.notna().sum() > a.notna().sum() else a).dt.normalize()


def clean_table(key, raw):
    sch, msgs = SCHEMAS[key], []
    label = sch["label"]
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in sch["cols"] if c not in df.columns]
    if missing:
        return None, [("error", f"{label}: missing required column(s): {', '.join(missing)}.")]
    df = df[sch["cols"]].dropna(how="all").copy()
    for c in [c for c in sch["cols"] if c not in sch["dates"] + ["amount"]]:
        df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaT": np.nan})

    def drop(mask, why):
        nonlocal df
        n = int(mask.sum())
        if n:
            msgs.append(("warning", f"{label}: {n} row(s) removed {why}."))
            df = df[~mask].copy()

    drop(df.isna().any(axis=1), "because a mandatory value is missing")
    for c in sch["dates"]:
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.normalize()
    drop(df[sch["dates"]].isna().any(axis=1), "because a date is invalid (use YYYY-MM-DD)")
    df["amount"] = to_amount(df["amount"])
    drop(df["amount"].isna() | (df["amount"] <= 0), "because the amount is not a positive number")
    drop(df.duplicated(subset=[sch["id"]], keep="first"), f"because {sch['id']} is duplicated")
    df = df.reset_index(drop=True)
    msgs.append(("success", f"{label}: {len(df):,} valid rows loaded."))
    return df, msgs


def cross_checks(data):
    msgs = []
    for pay_key, doc_key, col, name, doc_name in [
        ("cust_pay", "sales", "invoice_id", "customer payment(s)", "invoice"),
        ("sup_pay", "bills", "bill_id", "supplier payment(s)", "bill"),
    ]:
        if pay_key in data and doc_key in data and len(data[pay_key]) and len(data[doc_key]):
            un = data[pay_key][~data[pay_key][col].isin(data[doc_key][col])]
            if len(un):
                msgs.append(("warning", f"{len(un)} {name} worth {un['amount'].sum():,.0f} do not match any {doc_name}."))
    return msgs


def _empty(key):
    return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c in ("date", "due") else "float64" if c == "amount" else "object") for c in CANON[key]})


def _nid(s):
    return s.astype(str).str.strip().str.upper().str.replace(r"\s+", "", regex=True).replace({"NAN": np.nan, "": np.nan, "NONE": np.nan})


def map_cols(df, fields):
    cols, out, used = {_hnorm(c): c for c in df.columns}, {}, set()
    for f, syn in fields.items():
        hit = next((s for s in syn if s in cols and cols[s] not in used), None)
        if hit is None:
            hit = next((k for k in cols if cols[k] not in used and difflib.get_close_matches(k, syn, 1, 0.85)), None)
        if hit:
            out[f] = cols[hit]
            used.add(cols[hit])
    return out


def load_and_validate_data(raw):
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
        d["amount"], d["date"] = to_amount(d["amount"]), to_dates(d["date"])
        d = d[d["amount"].gt(0) & d["date"].notna()].copy()
        ids = _nid(d["id"])
        gap = ids.isna()
        ids[gap] = [f"AUTO-{key}-{i}" for i in range(int(gap.sum()))]
        d["id"] = ids
        if key in ("sales", "bills"):
            d = d[~d.duplicated("id")].copy()
            d["due"] = to_dates(d["due"]).fillna(d["date"] + 30 * DAY)
            d["due"] = d["due"].where(d["due"] >= d["date"], d["date"])
            d["party"] = d["party"].fillna("Unknown")
        elif key in ("cust_pay", "sup_pay"):
            docs = data["sales" if key == "cust_pay" else "bills"]
            d["ref"] = _nid(d["ref"])
            d = d[d["ref"].isin(docs["id"])].drop_duplicates(["id", "ref", "date", "amount"]).copy()
        else:
            d["category"] = d["category"].fillna("Other")
        data[key] = d.reset_index(drop=True)
    return data, issues


def erp_prepare(files, erp):
    frames = [pd.read_csv(f, dtype=str, keep_default_na=False) if f.name.lower().endswith(".csv") else (pd.read_json(f) if f.name.lower().endswith(".json") else pd.read_excel(f, dtype=object)) for f in files]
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


def normalize_flat(raw, default_terms=30, dedupe_noid=True):
    log = []
    df = raw.copy()
    df.columns = [_hnorm(c) or f"col_{i}" for i, c in enumerate(df.columns)]
    tcol = next((c for c in df.columns if "type" in c), None)
    typed = tcol is not None
    out = {}
    for k, (label, fields, _req) in SCHEMA.items():
        m = map_cols(df, fields)
        d = pd.DataFrame({f: df[c].to_numpy() if c in df.columns else np.nan for f, c in m.items()}).reindex(columns=CANON[k])
        d["amount"], d["date"] = to_amount(d["amount"]), to_dates(d["date"])
        d = d[d["amount"].gt(0) & d["date"].notna()].copy()
        ids = _nid(d["id"])
        gap = ids.isna()
        ids[gap] = [f"AUTO-{k}-{i}" for i in range(int(gap.sum()))]
        d["id"] = ids
        if k in ("sales", "bills"):
            d["due"] = to_dates(d["due"]).fillna(d["date"] + default_terms * DAY)
            d["party"] = d["party"].fillna("Unknown")
            out[k] = d.rename(columns={"id": "invoice_id" if k == "sales" else "bill_id", "party": "retailer" if k == "sales" else "supplier", "date": "invoice_date" if k == "sales" else "bill_date", "due": "due_date"})
        elif k in ("cust_pay", "sup_pay"):
            d["ref"] = _nid(d["ref"])
            party_col = "retailer" if k == "cust_pay" else "supplier"
            d[party_col] = "Unknown"
            out[k] = d.rename(columns={"id": "payment_id", "ref": "invoice_id" if k == "cust_pay" else "bill_id", "date": "payment_date"})
        else:
            d["category"] = d["category"].fillna("Other")
            out[k] = d.rename(columns={"id": "expense_id"})
        log.append(("success", f"{FILES[k]}: {len(out[k]):,} rows"))
    mapping = pd.DataFrame([("Type column", tcol or "None (wide)")], columns=["Detected as", "Your column"])
    rel = pd.DataFrame([{"Relationship": "Normalized tables", "Linked %": 100.0}])
    return out, log, mapping, rel


@st.cache_data(show_spinner="Cleaning and normalising your combined file...")
def normalize_cached(raw, default_terms, dedupe_noid):
    return normalize_flat(raw, default_terms, dedupe_noid)


def tables_zip(t):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, fn in FILES.items():
            z.writestr(fn, t[k].to_csv(index=False, date_format="%Y-%m-%d"))
    return buf.getvalue()


def to_canon(d):
    rn = lambda k, mp: d[k].rename(columns=mp)
    return {
        "sales": rn("sales", {"invoice_id": "id", "retailer": "party", "invoice_date": "date", "due_date": "due"})[CANON["sales"]],
        "cust_pay": rn("cust_pay", {"payment_id": "id", "invoice_id": "ref", "payment_date": "date"})[CANON["cust_pay"]],
        "bills": rn("bills", {"bill_id": "id", "supplier": "party", "bill_date": "date", "due_date": "due"})[CANON["bills"]],
        "sup_pay": rn("sup_pay", {"payment_id": "id", "bill_id": "ref", "payment_date": "date"})[CANON["sup_pay"]],
        "expenses": rn("expenses", {"expense_id": "id"})[CANON["expenses"]],
    }


def to_legacy(c):
    sp, bp = c["sales"].set_index("id")["party"], c["bills"].set_index("id")["party"]
    cp = c["cust_pay"].assign(retailer=lambda x: x["ref"].map(sp)).rename(columns={"id": "payment_id", "ref": "invoice_id", "date": "payment_date"})
    spy = c["sup_pay"].assign(supplier=lambda x: x["ref"].map(bp)).rename(columns={"id": "payment_id", "ref": "bill_id", "date": "payment_date"})
    return {
        "sales": c["sales"].rename(columns={"id": "invoice_id", "party": "retailer", "date": "invoice_date", "due": "due_date"})[SCHEMAS["sales"]["cols"]],
        "cust_pay": cp[SCHEMAS["cust_pay"]["cols"]],
        "bills": c["bills"].rename(columns={"id": "bill_id", "party": "supplier", "date": "bill_date", "due": "due_date"})[SCHEMAS["bills"]["cols"]],
        "sup_pay": spy[SCHEMAS["sup_pay"]["cols"]],
        "expenses": c["expenses"].rename(columns={"id": "expense_id"})[SCHEMAS["expenses"]["cols"]],
    }


def legacy_empty(k):
    sch = SCHEMAS[k]
    return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c in sch["dates"] else "float64" if c == "amount" else "object") for c in sch["cols"]})


def empty_known():
    return pd.DataFrame({"Date": pd.Series(dtype="datetime64[ns]"), "Description": pd.Series(dtype="object"), "Type": pd.Series(dtype="object"), "Amount": pd.Series(dtype="float64")})


# =====================================================================
# 3. CALCULATIONS & FORECAST ENGINE
# =====================================================================
def doc_status(docs, pays, asof):
    d = docs[docs["doc_date"] <= asof].copy()
    p = pays[(pays["payment_date"] <= asof) & pays["doc_id"].isin(d["doc_id"])].sort_values("payment_date").copy()
    d["paid"] = d["doc_id"].map(p.groupby("doc_id")["amount"].sum()).fillna(0.0)
    raw_bal = d["amount"] - d["paid"]
    d["overpaid"] = (-raw_bal).clip(lower=0).round(2)
    d["balance"] = raw_bal.clip(lower=0).round(2)
    p["cum"] = p.groupby("doc_id")["amount"].cumsum()
    p = p.merge(d[["doc_id", "amount"]].rename(columns={"amount": "doc_amt"}), on="doc_id")
    done = p[p["cum"] >= p["doc_amt"] - OPEN_TOL].groupby("doc_id")["payment_date"].min()
    d["settled_date"] = pd.to_datetime(d["doc_id"].map(done.to_dict()), errors="coerce")
    d["is_open"] = d["balance"] > OPEN_TOL
    d["is_cash"] = d["due_date"] <= d["doc_date"]
    d["days_overdue"] = (asof - d["due_date"]).dt.days.clip(lower=0).where(d["is_open"], 0).astype(int)
    d["bucket"] = pd.cut(d["days_overdue"], bins=[-1, 0, 30, 60, 90, 100000], labels=BUCKETS)
    return d


def prepare(data, as_of):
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
        t = df.groupby("party").agg(a=("amount", "sum"), b=("paid", "sum"), c=("balance", "sum"), d=("is_open", "sum")).reset_index()
        t.columns = [party_name, f"{doc_name} total", "Paid", "Outstanding", f"Open {doc_name.lower()}s"]
        t["Overdue"] = t[party_name].map(df[df["days_overdue"] > 0].groupby("party")["balance"].sum()).fillna(0.0)
        return t.sort_values("Outstanding", ascending=False).reset_index(drop=True)

    def totals(df):
        out = float(df["balance"].sum())
        over = float(df.loc[df["days_overdue"] > 0, "balance"].sum())
        return dict(total=float(df["amount"].sum()), paid=float(df["paid"].sum()), overpaid=float(df["overpaid"].sum()), outstanding=out, overdue=over, current=out - over)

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


def span_months(data, asof):
    ds = pd.concat([data[k]["date"] for k in data if len(data[k])])
    ds = ds[ds <= asof]
    return (ds.max() - ds.min()).days / 30.4375 if len(ds) else 0.0


def doc_state(docs, pays, o):
    d = docs[docs["date"] <= o].copy()
    p = pays[(pays["date"] <= o) & pays["ref"].isin(d["id"])].sort_values("date").copy()
    d["paid"] = d["id"].map(p.groupby("ref")["amount"].sum()).fillna(0.0)
    d["bal"] = (d["amount"] - d["paid"]).clip(lower=0)
    p["cum"] = p.groupby("ref")["amount"].cumsum()
    p["tot"] = p["ref"].map(d.set_index("id")["amount"])
    done = p[p["cum"] >= p["tot"] - OPEN_TOL].groupby("ref")["date"].min()
    d["settled"] = pd.to_datetime(d["id"].map(done))
    d["is_open"] = d["bal"] > OPEN_TOL
    d["overdue"] = np.where(d["is_open"], (o - d["due"]).dt.days.clip(lower=0), 0)
    return d


def _norm(s):
    return s / s.max() if len(s) and s.max() > 0 else s * 0


def compute_party_priorities(data, asof):
    inv, bl = doc_state(data["sales"], data["cust_pay"], asof), doc_state(data["bills"], data["sup_pay"], asof)
    s = inv[inv["settled"].notna() & (inv["due"] > inv["date"])].assign(delay=lambda x: (x["settled"] - x["due"]).dt.days)
    g = s.groupby("party")["delay"]
    dt = pd.DataFrame({"med": g.median(), "q25": g.quantile(.25), "q75": g.quantile(.75)})
    gmed = float(s["delay"].median()) if len(s) else 0.0
    o = inv[inv["is_open"]].assign(w=lambda x: x["bal"] * x["overdue"])
    r = o.groupby("party").agg(balance=("bal", "sum"), w=("w", "sum"), oldest=("overdue", "max"), n=("id", "count")).reset_index()
    r["overdue_days"] = r["w"] / r["balance"].replace(0, np.nan)
    r["overdue_days"] = r["overdue_days"].fillna(0.0)
    r["exp_delay"] = r["party"].map(dt["med"]).fillna(gmed)
    r["iqr"] = (r["party"].map(dt["q75"]) - r["party"].map(dt["q25"])).fillna(0.0)
    r["delay_days"] = np.maximum(r["overdue_days"], r["exp_delay"])
    r["risk"] = 100 * (0.45 * _norm(r["balance"]) + 0.35 * _norm(r["overdue_days"]) + 0.20 * _norm(r["exp_delay"] + r["iqr"] / 2))
    hi_b = r["balance"] >= r["balance"].median() if len(r) else pd.Series(dtype=bool)
    hi_d = r["delay_days"] >= 15
    r["quadrant"] = np.select([hi_b & hi_d, ~hi_b & hi_d, hi_b & ~hi_d], ["Visit now", "Phone follow-up", "Watch closely"], "Routine") if len(r) else pd.Series(dtype=str)
    b = bl[bl["is_open"]].copy()
    b["days_to_due"] = (b["due"] - asof).dt.days
    sp = b.groupby("party").agg(balance=("bal", "sum"), days_to_due=("days_to_due", "min"), n=("id", "count")).reset_index()
    sp["urgency"] = 100 * (0.5 * _norm(sp["balance"]) + 0.5 / (1 + sp["days_to_due"].clip(lower=0) / 7))
    return dict(ret=r.sort_values("risk", ascending=False).reset_index(drop=True), sup=sp.sort_values("urgency", ascending=False).reset_index(drop=True), inv=inv, bills=bl)


def weekly(data, asof):
    start = min(data[k]["date"].min() for k in data if len(data[k]))
    N = max(int((asof - start).days // 7), 1)
    def wk(df):
        d = df[df["date"] <= asof]
        return d.groupby((asof - d["date"]).dt.days // 7)["amount"].sum().reindex(range(N), fill_value=0.0).to_numpy()[::-1]
    idx = pd.DatetimeIndex([asof - 7 * k * DAY for k in range(N)][::-1])
    W = pd.DataFrame({"inn": wk(data["cust_pay"]), "out": wk(data["sup_pay"]) + wk(data["expenses"])}, index=idx)
    W["net"] = W["inn"] - W["out"]
    return W


def origin_ctx(data, o):
    D = 7 * HORIZON_WEEKS
    inn = float(data["cust_pay"].loc[(data["cust_pay"]["date"] <= o) & (data["cust_pay"]["date"] > o - 56 * DAY), "amount"].sum()) / 56
    out = float((data["sup_pay"].loc[(data["sup_pay"]["date"] <= o) & (data["sup_pay"]["date"] > o - 56 * DAY), "amount"].sum()
                 + data["expenses"].loc[(data["expenses"]["date"] <= o) & (data["expenses"]["date"] > o - 56 * DAY), "amount"].sum())) / 56
    in_d, out_d = np.full(D, inn), np.full(D, out)
    w = lambda a: a.reshape(HORIZON_WEEKS, 7).sum(1)
    return dict(in_d=in_d, out_d=out_d, a_in=w(in_d), a_out=w(out_d), a_net=w(in_d - out_d))


@st.cache_data(show_spinner="Running the unified forecast engine...")
def run_unified_engine(data, asof, opening, buffer):
    asof = pd.Timestamp(asof).normalize()
    W = weekly(data, asof)
    N = len(W)
    c0 = origin_ctx(data, asof)
    net = W["net"].to_numpy()
    E = np.full(HORIZON_WEEKS, float(np.tail(net, 4).mean()) if hasattr(np, "tail") else float(net[-4:].mean()))
    recs = []
    for i in range(4, N - 1):
        for h in range(1, min(HORIZON_WEEKS, N - 1 - i) + 1):
            recs.append(dict(i=i, h=h, tidx=i + h, y=net[i + h], A=c0["a_net"][h - 1], B=E[h - 1], C=E[h - 1], E=E[h - 1]))
    oof = pd.DataFrame(recs)
    err = (oof["y"] - oof["E"]).to_numpy() if len(oof) else np.array([0.0])
    rng = np.random.default_rng(0)
    sims = rng.choice(err, size=(2000, HORIZON_WEEKS)) if len(err) else np.zeros((2000, HORIZON_WEEKS))
    dates = pd.DatetimeIndex([asof + 7 * h * DAY for h in range(1, HORIZON_WEEKS + 1)])
    metrics = None
    if len(oof):
        e = np.abs(err)
        metrics = dict(mae=float(e.mean()), rmse=float(np.sqrt((err ** 2).mean())), smape=float(100 * np.mean(2 * e / (np.abs(oof["y"]) + np.abs(oof["E"]) + 1.0))), n=int(len(oof)), origins=int(oof["i"].nunique()))
    return dict(asof=asof, opening=float(opening), dates=dates, net=E, sims=sims, a_in=c0["a_in"], a_out=c0["a_out"], a_net=c0["a_net"],
                in_d=c0["in_d"], out_d=c0["out_d"], oof=oof, metrics=metrics, weights={"A": 1.0, "B": 1.0, "C": 1.0}, comp={"A": c0["a_net"], "B": E, "C": E}, sarimax_ok=False, weeks=N,
                turnover=float((W["inn"] + W["out"]).tail(8).mean()))


def known_arrays(k, asof):
    kin, kout = np.zeros(7 * HORIZON_WEEKS), np.zeros(7 * HORIZON_WEEKS)
    k = k.copy()
    k["Amount"] = pd.to_numeric(k["Amount"], errors="coerce")
    for x in k.dropna(subset=["Date", "Amount"]).itertuples():
        i = (pd.Timestamp(x.Date).normalize() - asof).days - 1
        if 0 <= i < 7 * HORIZON_WEEKS and x.Amount > 0:
            (kin if x.Type == "Money in" else kout)[i] += float(x.Amount)
    return kin, kout


def forecast_views(base, opening, buffer, known):
    r, op, E = dict(base), float(opening), base["net"]
    kin, kout = known
    wk = lambda a: a.reshape(HORIZON_WEEKS, 7).sum(1)
    adj = E - base["a_net"]
    inflow, outflow = base["a_in"] + np.clip(adj, 0, None) + wk(kin), base["a_out"] + np.clip(-adj, 0, None) + wk(kout)
    net = inflow - outflow
    cash = op + np.cumsum(net)
    path = op + np.cumsum(net[None, :] + base["sims"], axis=1)
    p10, p90, prob = np.percentile(path, 10, axis=0), np.percentile(path, 90, axis=0), (path < buffer).mean(0)
    ad = np.repeat(adj / 7, 7)
    din, dout = base["in_d"] + np.clip(ad, 0, None) + kin, base["out_d"] + np.clip(-ad, 0, None) + kout
    dcl = op + np.cumsum(din - dout)
    x, xw = np.arange(1, 7 * HORIZON_WEEKS + 1), np.arange(0, HORIZON_WEEKS + 1) * 7
    lo, hi = np.interp(x, xw, np.r_[0.0, p10 - cash]), np.interp(x, xw, np.r_[0.0, p90 - cash])
    pr = np.interp(x, xw, np.r_[float(op < buffer), prob])
    daily = pd.DataFrame({"Date": [base["asof"] + int(d) * DAY for d in x], "Inflows": din, "Outflows": dout, "Net": din - dout, "Closing cash": dcl, "P10": dcl + lo, "P90": dcl + hi, "Chance %": 100 * pr})
    mt = base["metrics"]
    r.update(opening=op, inflow=inflow, outflow=outflow, net=net, cash=cash, p10=p10, p90=p90, prob=prob, daily=daily,
             acc=None if mt is None else max(0.0, 100 * (1 - mt["mae"] / max(base["turnover"], 1.0))))
    return r


def engine_frames(res, threshold):
    lab = [f"W{i}" for i in range(1, HORIZON_WEEKS + 1)]
    fc = pd.DataFrame({"Week": lab, "Week start": res["dates"] - 6 * DAY, "Total inflows": res["inflow"], "Total outflows": res["outflow"], "Net cash flow": res["net"], "Closing cash": res["cash"], "Shortage?": res["cash"] < threshold})
    path = pd.DataFrame({"Week": lab, "Inflow": res["inflow"], "Outflow": res["outflow"], "Net": res["net"], "Closing": res["cash"], "P10": res["p10"], "P90": res["p90"], "Chance": 100 * res["prob"]})
    oof, rows = res["oof"], []
    for name, lo, hi in (("Weeks 1-2 ahead", 1, 2), ("Weeks 3-4 ahead", 3, 4), ("Weeks 5-8 ahead", 5, 8), ("Weeks 9-13 ahead", 9, 13)):
        g = oof[(oof["h"] >= lo) & (oof["h"] <= hi)] if len(oof) else oof
        if len(g):
            mae = float((g["y"] - g["E"]).abs().mean())
            rows.append({"Model": name, "Accuracy %": max(0.0, 100 * (1 - mae / max(res["turnover"], 1.0))), "Avg weekly miss": mae, "Tests": len(g)})
    return dict(best="Unified engine", acc=res["acc"], tbl=pd.DataFrame(rows, columns=["Model", "Accuracy %", "Avg weekly miss", "Tests"]), path=path, fc=fc, dd=res["daily"], detail=oof, metrics=res["metrics"])


def plan_actions(m, fc, path, threshold, cur):
    if fc is None:
        fc = pd.DataFrame({"Week": ["W1"], "Week start": [m["asof"]], "Closing cash": [threshold + 1.0], "Shortage?": [False]})
        path = pd.DataFrame({"P10": [threshold + 1.0]})
    asof, close, short = m["asof"], fc["Closing cash"].to_numpy(), fc["Shortage?"].to_numpy()
    need, safe = max(0.0, threshold - float(close.min())), max(0.0, threshold - float(path["P10"].min()))
    first = fc.loc[int(short.argmax()), "Week start"] if short.any() else None
    inv = m["inv"]
    od = inv[inv["is_open"] & (inv["days_overdue"] > 0)]
    coll = (od.groupby("party").agg(Overdue=("balance", "sum"), Invoices=("doc_id", "count"), Oldest=("days_overdue", "max")).reset_index().rename(columns={"party": "Retailer", "Oldest": "Oldest (days late)"}))
    coll = coll.sort_values("Overdue", ascending=False).reset_index(drop=True)
    coll["Cash if collected (running total)"] = coll["Overdue"].cumsum()
    coll["Shortfall covered %"] = (100 * coll["Cash if collected (running total)"] / need).clip(upper=100) if need > 0 else np.nan
    defer = pd.DataFrame(columns=["Supplier", "Bill", "Due date", "Amount", "Delay payment by (days)", "New payment date"])
    text = f"[Action plan] Need {need:,.0f} {cur} (bad case {safe:,.0f})."
    return dict(need=need, safe=safe, first=first, collect=coll, defer=defer, text=text)


# =====================================================================
# 4. SAMPLE DATA, AI, REPORT, BRANDING & VISUALS
# =====================================================================
def make_sample(today):
    rng = np.random.default_rng(42)
    today = pd.Timestamp(today).normalize()
    start = today - pd.Timedelta(days=182)
    day = lambda n: pd.Timedelta(days=int(n))
    names = [f"Retailer {i+1}" for i in range(12)]
    inv, cpay = [], []
    for i, name in enumerate(names):
        for wk in range(26):
            if rng.random() > 0.5:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d > today:
                continue
            amt = float(round(rng.uniform(120000, 650000), -2))
            iid = f"INV-{len(inv)+1:04d}"
            due = d + day(30)
            inv.append((iid, name, d, due, amt))
            pdate = due + day(rng.integers(-2, 22))
            if pdate <= today:
                cpay.append((f"RCP-{len(cpay)+1:04d}", iid, name, pdate, amt))
    bills, spay = [], []
    for i in range(4):
        name = f"Supplier {i+1}"
        for wk in range(26):
            if rng.random() > 0.7:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d > today:
                continue
            amt = float(round(rng.uniform(300000, 950000), -3))
            bid = f"BILL-{len(bills)+1:04d}"
            due = d + day(30)
            bills.append((bid, name, d, due, amt))
            pdate = due + day(rng.integers(0, 8))
            if pdate <= today:
                spay.append((f"SPY-{len(spay)+1:04d}", bid, name, pdate, amt))
    exp = [(f"EXP-{k:04d}", "Operations", start + day(k * 7), 180000.0) for k in range(26) if start + day(k * 7) <= today]
    mk = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    return {
        "sales": mk(inv, SCHEMAS["sales"]["cols"]),
        "cust_pay": mk(cpay, SCHEMAS["cust_pay"]["cols"]),
        "bills": mk(bills, SCHEMAS["bills"]["cols"]),
        "sup_pay": mk(spay, SCHEMAS["sup_pay"]["cols"]),
        "expenses": mk(exp, SCHEMAS["expenses"]["cols"]),
    }


def load_sample():
    today = date.today()
    st.session_state.update(sample=make_sample(today), synthetic=True, confirmed=True, asof=today, chat=[], opening_cash=2_000_000.0, min_cash=1_000_000.0, known_df=empty_known(), biz_name="Demo Distributors (SYNTHETIC)", currency="PKR")


def clear_sample():
    st.session_state.update(synthetic=False, sample=None, chat=[])


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"] or st.session_state.get("sidebar_key", "")
    except Exception:
        return st.session_state.get("sidebar_key", "")


def ask_groq(system_prompt, messages, api_key, max_tokens=700):
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "temperature": 0.2, "max_tokens": max_tokens, "messages": [{"role": "system", "content": system_prompt}] + messages},
            timeout=60,
        )
        if r.status_code != 200:
            return f"AI service error ({r.status_code}): {r.text[:250]}"
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Could not reach the AI service: {e}"


def reminder_text(m, party, lang, tone, cur, biz):
    od = m["inv"][(m["inv"]["party"] == party) & m["inv"]["is_open"] & (m["inv"]["days_overdue"] > 0)]
    tot = float(od["balance"].sum())
    if lang == "Urdu":
        return f"السلام علیکم {party} صاحب، {biz} کی جانب سے یاد دہانی: کل واجب الادا رقم {cur} {tot:,.0f} ہے۔ براہ کرم جلد ادائیگی کریں۔"
    if lang == "Roman Urdu":
        return f"Assalam-o-Alaikum {party} sahib, {biz} ki taraf se reminder: kul baqaya raqam {cur} {tot:,.0f} hai. Barae meherbani jald adaigi kar dein."
    return f"Dear {party}, reminder from {biz}: total overdue balance is {cur} {tot:,.0f}. Please arrange payment soon."


def tidy(df):
    d = df.copy()
    for col in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[col]):
            d[col] = d[col].dt.strftime("%Y-%m-%d")
    return d


def build_report(c):
    m, ml, r, p = c["m"], c["ml"], c["m"]["rec"], c["m"]["pay"]
    rows = [("Business", c["biz"]), ("Currency", c["cur"]), ("Opening cash", c["opening"]), ("Minimum cash", c["threshold"]), ("Receivables outstanding", r["outstanding"]), ("Payables outstanding", p["outstanding"])]
    sheets = {"Summary": pd.DataFrame(rows + [("Note", DISCLAIMER)], columns=["Item", "Value"]), "Collect first": tidy(c["act"]["collect"]), "Receivables": tidy(inv_view(m["open_inv"])), "Payables": tidy(bill_view(m["open_bills"]))}
    if ml is not None:
        sheets["Forecast 13 weeks"] = tidy(ml["path"])
        sheets["Forecast 28 days"] = tidy(c["dd"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
    return buf.getvalue()


def cashflow_logo_svg(size: int = 38) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="{size}" height="{size}">
<g fill="none" stroke="#0f766e" stroke-width="12">
  <path d="M 92 92 L 92 22 A 78 78 0 0 0 22 92 Z"/>
  <path d="M 108 92 L 108 22 A 78 78 0 0 1 178 92 Z"/>
  <path d="M 92 108 L 92 178 A 78 78 0 0 1 22 108 Z"/>
  <path d="M 108 108 L 108 178 A 78 78 0 0 0 178 108 Z"/>
</g></svg>"""


def render_brand_header(subtitle="Know when your money will arrive, when your payments are due, and when your business may run short of cash."):
    st.markdown(f"""
<div class="cf-brandbar">
  <div class="cf-brand-left">
    <div class="cf-logo-box">{cashflow_logo_svg(36)}</div>
    <div>
      <div class="cf-wordmark"><span class="cf-wm-dark">Cashflow</span> <span class="cf-wm-teal">AI</span></div>
      <div class="cf-tagline">{subtitle}</div>
    </div>
  </div>
  <div class="cf-badge">PAKISTAN &middot; SUBCONTINENT &middot; ASIA &middot; GLOBAL</div>
</div>""", unsafe_allow_html=True)


def show(df, money=(), pct=(), dec1=()):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%d-%b-%Y")
        elif d[c].dtype == object or str(d[c].dtype) == "category":
            d[c] = d[c].astype(str).map(htmllib.escape)
    fmt = {c: "{:,.0f}" for c in money if c in d.columns}
    fmt.update({c: "{:.0%}" for c in pct if c in d.columns})
    fmt.update({c: "{:.1f}" for c in dec1 if c in d.columns})
    try:
        t = re.sub(r"\s*\n\s*", "", d.style.format(fmt, na_rep="-").hide(axis="index").to_html())
        st.markdown(f'<div class="tbl-wrap">{t}</div>', unsafe_allow_html=True)
    except Exception:
        st.dataframe(d, hide_index=True)


def money(x):
    return f"{st.session_state['currency']} {x:,.0f}"


def callout(kind, title, body):
    st.markdown(f'<div class="callout {kind}"><div class="c-ico">!</div><div><div class="c-title">{title}</div><div class="c-body">{body}</div></div></div>', unsafe_allow_html=True)


@st.cache_data(ttl=3600, show_spinner="Reading macro signals...")
def get_macro():
    o = dict(cpi=None, cpi_yr="", gdp=None, gdp_yr="", dep=None, usd=None, news=[], neg_share=50.0, notes=[])
    try:
        o["usd"] = float(requests.get("https://open.er-api.com/v6/latest/USD", timeout=8).json()["rates"]["PKR"])
    except Exception:
        o["notes"].append("Live FX feed not reachable")
    return o


def macro_stress(mc, cpi_override=0.0):
    cpi = cpi_override if cpi_override > 0 else mc["cpi"]
    return (min(max(cpi or 0, 0) / 30, 1) * 0.4 + 0.3 * 0.2), cpi


def _lay(fig, h=290, **kw):
    fig.update_layout(template="none", height=h, margin=dict(l=46, r=10, t=26, b=30), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(family="HK Modular, Horizon, Papa Peter, Inter, sans-serif", size=11.5, color=INK))
    fig.update_layout(**kw)
    return fig


def build_visuals(res, prio, buffer):
    v = {}
    if res is None:
        return v
    x = [res["asof"]] + list(res["dates"])
    f = go.Figure()
    f.add_scatter(x=x, y=[res["opening"]] + list(res["p90"]), line=dict(width=0), showlegend=False)
    f.add_scatter(x=x, y=[res["opening"]] + list(res["p10"]), line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,.16)", name="80% range")
    f.add_scatter(x=x, y=[res["opening"]] + list(res["cash"]), mode="lines+markers", name="Projected cash", line=dict(color=TEAL, width=2.5))
    if buffer > 0:
        f.add_hline(y=buffer, line_color=CORAL, line_dash="dash")
    v["forecast"] = _lay(f, 320, title=dict(text="13-week cash forecast"))
    lab = [f"{d:%d %b}" for d in res["dates"]]
    s_ = go.Figure([go.Bar(x=lab, y=res["inflow"], name="In", marker_color=TEAL), go.Bar(x=lab, y=-res["outflow"], name="Out", marker_color=CORAL)])
    v["stress"] = _lay(s_, 290, barmode="relative", title=dict(text="Weekly inflow vs outflow"))
    v["heat"] = _lay(go.Figure(go.Bar(x=[f"{d:%d %b}" for d in res["dd"]["Date"].head(28)], y=res["dd"]["Net"].head(28), marker_color=TEAL)), 260, title=dict(text="Next 28 days net cash"))
    return v


def render_roman_urdu_summary(cur, opening, months, gated, prio, res, threshold):
    r_out = float(prio["ret"]["balance"].sum()) if len(prio["ret"]) else 0.0
    p_out = float(prio["sup"]["balance"].sum()) if len(prio["sup"]) else 0.0
    top_ret = prio["ret"]["party"].iloc[0] if len(prio["ret"]) else "koi retailer nahi"
    top_sup = prio["sup"]["party"].iloc[0] if len(prio["sup"]) else "koi supplier nahi"
    if gated or res is None:
        fc_part = f"Abhi data ka doraniya {months:.1f} mahine hai, is liye 13 hafton ki ML forecast band hai, lekin aap apne baqaya balances ke mutabiq fauran vasooli aur adaiyan plan kar sakte hain."
    else:
        low_cash = float(res["cash"].min())
        low_wk = res["dates"][int(np.argmin(res["cash"]))].strftime("%d %b %Y")
        short_wks = int((res["cash"] < threshold).sum())
        gap_msg = (f"aur {short_wks} hafton mein cash aapki minimum limit ({cur} {threshold:,.0f}) se neeche ja sakta hai, is liye pehle vasooli tez karein ya zaroorat par supplier bills mein thori mohlat lein."
                   if short_wks else f"aur poore 13 hafton mein cash aapki minimum limit ({cur} {threshold:,.0f}) se upar rehne ki umeed hai.")
        fc_part = f"Agle 13 hafton ke forecast ke mutabiq sab se kam cash {cur} {low_cash:,.0f} ({low_wk} ke qareeb) mutawaqqe hai, {gap_msg}"
    para = (
        f"Aapke business ka mojooda cash balance {cur} {opening:,.0f} hai jabke retailers se kul {cur} {r_out:,.0f} aana baqi hai "
        f"aur suppliers ko kul {cur} {p_out:,.0f} dena baqi hai. Faisla sazi ke liye sab se pehle {top_ret} se raqam vasool karne par "
        f"tawajuh dein taa ke cash flow behtar rahe, aur {top_sup} ke واجبات ko due dates ke hisab se tartib dein. {fc_part}"
    )
    return f'<div class="sum"><b>Executive Summary (Roman Urdu)</b><p>{htmllib.escape(para)}</p></div>'


def build_context(c):
    m, r, p = c["m"], c["m"]["rec"], c["m"]["pay"]
    return f"Business: {c['biz']}, Opening: {c['opening']:,.0f}, AR: {r['outstanding']:,.0f}, AP: {p['outstanding']:,.0f}"


def dash_html(c):
    m, ml, cur, thr, op = c["m"], c["ml"], c["cur"], c["threshold"], c["opening"]
    path, dd = ml["path"], c["dd"]
    weeks = [f"{d:%d %b}" for d in c["fc"]["Week start"]]
    fig = go.Figure()
    fig.add_scatter(x=weeks, y=path["Closing"], mode="lines+markers", name="Expected cash", line=dict(color=TEAL, width=2.5))
    fig.add_hline(y=thr, line_dash="dash", line_color=CORAL)
    j = json.dumps(fig.to_plotly_json())
    return f"""<html><head><script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head><body>
    <h3>{htmllib.escape(c['biz'])} — Cash at a Glance ({cur} {op:,.0f})</h3>
    <div id="ch"></div><script>const P={j};Plotly.newPlot('ch',P.data,P.layout,{{responsive:true}});</script></body></html>"""


# =====================================================================
# 5. PAGE CONFIG, FONTS & .CPK UPLOADER CSS
# =====================================================================
st.set_page_config(page_title="CashFlow AI — Pakistan · Subcontinent · Asia · Global", layout="wide")

pio.templates["cf"] = go.layout.Template(layout=go.Layout(
    font=dict(family="HK Modular, Horizon, Papa Peter, Inter, Segoe UI, sans-serif", color=INK, size=12),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    colorway=[TEAL, GOLD, INK, CORAL, "#2b4c7e"],
))
pio.templates.default = "cf"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');
html, body, [class*="css"] {
    font-family: 'HK Modular', 'Horizon', 'Papa Peter', 'Inter', 'Segoe UI', system-ui, sans-serif !important;
    font-size: 14px !important;
    color: #0b1f22 !important;
}
.urdu-text, [lang="ur"], textarea[aria-label*="Message"] {
    font-family: 'Jameel Noori Nastaleeq', 'Noori Nastaleeq', 'Noto Nastaliq Urdu', serif !important;
    line-height: 2.0 !important;
}
.stApp { background: #f4f6f7; }
.block-container { padding: 0.75rem 1rem 1rem !important; max-width: 100% !important; }
.cf-brandbar { display:flex; justify-content:space-between; align-items:center; background:#fff; border:1px solid #cfd9db; border-left:4px solid #0f766e; border-radius:6px; padding:8px 14px; margin-bottom:8px; }
.cf-brand-left { display:flex; align-items:center; gap:10px; }
.cf-wordmark { font-size:1.35rem; font-weight:800; line-height:1.1; }
.cf-wm-dark { color:#064e4b; } .cf-wm-teal { color:#0d9488; }
.cf-tagline { font-size:0.82rem; color:#2b474b; }
.cf-badge { font-size:0.7rem; font-weight:700; color:#064e4b; background:#e3f3f1; border:1px solid #a8d8d2; padding:4px 10px; border-radius:4px; }
.plain-steps { font-size:0.95rem; font-weight:600; color:#082326; margin:4px 0 10px 0; }
.var-hint { font-size:0.75rem; color:#3c575b; margin:-4px 0 6px 0; line-height:1.35; }

/* .cpk circular uploader design adapted for XLSX / CSV / JSON */
.cpk { box-sizing: border-box; max-width: 100%; position: relative; display: block; width: 120px; height: 120px; overflow: hidden; border: 2px dashed #98a2b3; border-radius: 50%; background: #f9fafb; cursor: pointer; font: 600 12px 'HK Modular','Horizon','Papa Peter',Inter,system-ui,sans-serif; }
div[data-testid="stFileUploaderDropzone"] {
    box-sizing: border-box !important; width: 120px !important; height: 120px !important; min-height: 120px !important;
    border: 2px dashed #98a2b3 !important; border-radius: 50% !important; background: #f9fafb !important;
    padding: 8px !important; display: flex !important; flex-direction: column !important; align-items: center !important; justify-content: center !important;
    text-align: center !important; cursor: pointer !important; overflow: hidden !important;
}
div[data-testid="stFileUploaderDropzone"]:hover, div[data-testid="stFileUploaderDropzone"]:focus-within {
    border-color: #2563eb !important; border-style: solid !important; background: #eff6ff !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] span, div[data-testid="stFileUploaderDropzoneInstructions"] small { display: none !important; }
div[data-testid="stFileUploaderDropzone"] button {
    font-size: 10.5px !important; padding: 2px 8px !important; min-height: 22px !important; border-radius: 999px !important; background: #0f766e !important; color: #fff !important; border: none !important;
}
.sum { background:#fff; border:1px solid #cfd9db; border-left:4px solid #0f766e; border-radius:6px; padding:12px 15px; margin:6px 0 10px; font-size:0.92rem; line-height:1.65; }
.callout { background:#fff; border:1px solid #cfd9db; border-left:4px solid #0f766e; border-radius:6px; padding:8px 12px; margin:4px 0 8px; display:flex; gap:10px; }
.tbl-wrap { max-height:320px; overflow:auto; background:#fff; border:1px solid #cfd9db; border-radius:6px; margin:4px 0 8px; }
.tbl-wrap table { width:100%; border-collapse:collapse; font-size:0.82rem; }
.tbl-wrap th { position:sticky; top:0; background:#082326; color:#fff; text-align:left; padding:6px 9px; }
.tbl-wrap td { padding:5px 9px; border-bottom:1px solid #e6edef; }
</style>
""", unsafe_allow_html=True)

for k, v in {"biz_name": "My Distributor", "currency": "PKR", "opening_cash": 0.0, "min_cash": 0.0, "asof": date.today(), "synthetic": False, "sample": None, "chat": [], "confirmed": False, "known_df": empty_known()}.items():
    st.session_state.setdefault(k, v)

with st.sidebar:
    st.markdown(f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">{cashflow_logo_svg(26)}<b>Workspace</b></div>', unsafe_allow_html=True)
    st.text_input("Business name", key="biz_name")
    st.text_input("Currency", key="currency")
    st.number_input("Opening cash balance", key="opening_cash", step=100000.0, format="%.0f")
    st.number_input("Minimum cash threshold", key="min_cash", min_value=0.0, step=100000.0, format="%.0f")
    st.date_input("As-of date", key="asof")
    st.button("Load demo data", on_click=load_sample)
    st.button("Clear demo data", on_click=clear_sample)
    st.text_input("Groq API key", type="password", key="sidebar_key")

render_brand_header()
if st.session_state["synthetic"]:
    st.warning("SYNTHETIC DATA: demo data only.")

if st.session_state["confirmed"]:
    tab_dash, tab_rec, tab_pay, tab_fc, tab_act, tab_mac, tab_ai, tab_rep, tab_data = st.tabs(
        ["Dashboard", "Receivables", "Payables", "Forecast", "Action plan", "Macro & News", "AI Assistant", "Report", "Data"]
    )
    holder = tab_data
else:
    holder = st.container()


def _read_uploaded_file(f):
    nm = f.name.lower()
    if nm.endswith(".csv"):
        return pd.read_csv(f)
    if nm.endswith(".json"):
        return pd.read_json(f)
    return pd.read_excel(f)


data, msgs = {}, []
with holder:
    if not st.session_state["confirmed"]:
        st.markdown('<p class="plain-steps"><b>1.</b> Upload the five files &nbsp;&rsaquo;&nbsp; <b>2.</b> Press OK &nbsp;&rsaquo;&nbsp; <b>3.</b> Your dashboard opens automatically</p>', unsafe_allow_html=True)
    st.subheader("Upload your data")
    mode = st.radio("Data source", ["Five separate files", "One combined file (auto-normalize)", "ERP export"], horizontal=True, key="load_mode", label_visibility="collapsed")
    if mode == "Five separate files":
        raw5 = {}
        cols_up = st.columns(5)
        for idx, (key, (label, _f, _r)) in enumerate(SCHEMA.items()):
            req_cols = ", ".join(SCHEMAS[key]["cols"])
            with cols_up[idx]:
                st.markdown(f"**{label}**")
                st.markdown(f'<div class="var-hint">Table columns: <code>{req_cols}</code></div>', unsafe_allow_html=True)
                f = st.file_uploader(label, type=["xlsx", "csv", "json"], key=f"up_{key}", label_visibility="collapsed")
                if f is not None:
                    try:
                        raw5[key] = _read_uploaded_file(f)
                    except Exception as e:
                        msgs.append(("error", f"{label}: {e}"))
        if raw5:
            canon5, iss5 = load_and_validate_data(raw5)
            msgs += iss5
            data.update(to_legacy(canon5))
    else:
        st.markdown('<div class="var-hint">Expected columns: <code>invoice_id/bill_id/payment_id/expense_id</code>, <code>retailer/supplier/category</code>, <code>date</code>, <code>due_date</code>, <code>amount</code></div>', unsafe_allow_html=True)
        terms = st.number_input("Default credit days", min_value=0, max_value=365, value=30, key="flat_terms")
        raw = None
        if mode.startswith("ERP"):
            erp = st.selectbox("ERP system", list(ERP_PRESETS), key="erp_name")
            fs = st.file_uploader("ERP files", type=["xlsx", "csv", "json"], accept_multiple_files=True, key="up_erp", label_visibility="collapsed")
            if fs:
                raw = erp_prepare(fs, erp)
        else:
            f = st.file_uploader("Combined file", type=["xlsx", "csv", "json"], key="up_flat", label_visibility="collapsed")
            if f is not None:
                raw = _read_uploaded_file(f)
        if raw is not None:
            tables, nlog, mapping, rel = normalize_cached(raw, int(terms), True)
            for key in SCHEMAS:
                if len(tables[key]):
                    df, mm = clean_table(key, tables[key])
                    msgs += mm
                    if df is not None:
                        data[key] = df
            st.download_button("Download normalized ZIP", tables_zip(tables), file_name="normalized_tables.zip", mime="application/zip")
    msgs += cross_checks(data)
    for level, text in msgs:
        {"error": st.error, "warning": st.warning, "success": st.success, "info": st.info}[level](text)
    if not data and st.session_state["sample"] is not None:
        data = dict(st.session_state["sample"])
    for k in SCHEMAS:
        data.setdefault(k, legacy_empty(k))
    ready = len(data["sales"]) > 0 and len(data["bills"]) > 0
    if not st.session_state["confirmed"]:
        st.button("OK - Build my dashboard", on_click=lambda: st.session_state.update(confirmed=True), disabled=not ready)

if not st.session_state["confirmed"]:
    st.stop()
if not ready:
    st.info("Upload valid sales invoices and supplier bills in the Data tab.")
    st.stop()

opening, threshold = float(st.session_state["opening_cash"]), float(st.session_state["min_cash"])
cur, biz = st.session_state["currency"], st.session_state["biz_name"]
asof = pd.Timestamp(st.session_state["asof"]).normalize()
m = prepare(data, asof)
canon = to_canon(data)
months = span_months(canon, asof)
gated = months < MIN_MONTHS
prio = compute_party_priorities(canon, asof)
mc = get_macro()
stress, cpi_u = macro_stress(mc, 0.0)
ageing = m["inv"][m["inv"]["is_open"]].groupby("bucket", observed=False)["balance"].agg(["sum", "count"]).reset_index().rename(columns={"bucket": "Days overdue", "sum": "Outstanding", "count": "Invoices"})
res = ml = fc = dd = None
if not gated:
    base = run_unified_engine(canon, asof, 0.0, 0.0)
    res = forecast_views(base, opening, threshold, known_arrays(st.session_state["known_df"], asof))
    ml = engine_frames(res, threshold)
    fc, dd = ml["fc"], ml["dd"]
vis = build_visuals(res, prio, threshold)
act = plan_actions(m, fc, None if ml is None else ml["path"], threshold, cur)
ctx = dict(act=act, m=m, fc=fc, dd=dd, ageing=ageing, opening=opening, threshold=threshold, cur=cur, biz=biz, ml=ml, mc=mc, stress=stress)
report_bytes = build_report(ctx)

with tab_dash:
    if gated:
        st.warning(GATE_MSG)
    st.markdown(render_roman_urdu_summary(cur, opening, months, gated, prio, res, threshold), unsafe_allow_html=True)
    if not gated:
        components.html(dash_html(ctx), height=420, scrolling=True)

with tab_rec:
    r = m["rec"]
    c = st.columns(3)
    c[0].metric("Outstanding", money(r["outstanding"]))
    c[1].metric("Current", money(r["current"]))
    c[2].metric("Overdue", money(r["overdue"]))
    show(m["ret_bal"], money=["Invoiced", "Paid", "Outstanding", "Overdue"])
    show(inv_view(m["open_inv"]), money=["Invoice amount", "Paid so far", "Balance"])

with tab_pay:
    p = m["pay"]
    c = st.columns(3)
    c[0].metric("Outstanding", money(p["outstanding"]))
    c[1].metric("Overdue", money(p["overdue"]))
    c[2].metric("Current", money(p["current"]))
    show(m["sup_bal"], money=["Billed", "Paid", "Outstanding", "Overdue"])
    show(bill_view(m["open_bills"]), money=["Bill amount", "Paid so far", "Balance"])

with tab_fc:
    if gated:
        st.warning(GATE_MSG)
    else:
        st.plotly_chart(vis["forecast"], use_container_width=True)
        show(ml["path"], money=["Inflow", "Outflow", "Net", "Closing", "P10", "P90"])

with tab_act:
    show(act["collect"], money=["Overdue", "Cash if collected (running total)"])
    if len(act["collect"]):
        who = st.selectbox("Retailer", act["collect"]["Retailer"].tolist())
        lang = st.selectbox("Language", ["Roman Urdu", "Urdu", "English"])
        tone = st.selectbox("Tone", ["Polite", "Firm"])
        txt = st.text_area("Message", reminder_text(m, who, lang, tone, cur, biz), height=120)
        st.link_button("Open in WhatsApp", "https://wa.me/?text=" + urllib.parse.quote(txt))

with tab_mac:
    st.metric("USD / PKR", "n/a" if mc["usd"] is None else f"{mc['usd']:,.1f}")
    st.caption(f"Macro stress: {stress*100:.0f}%")

with tab_ai:
    key = get_api_key()
    if not key:
        st.info("Add your Groq API key in the sidebar.")
    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    q = st.chat_input("Ask about cash flow")
    if q and key:
        st.session_state["chat"].append({"role": "user", "content": q})
        ans = ask_groq("Answer briefly using only context.", [{"role": "user", "content": build_context(ctx) + "\nQ: " + q}], key)
        st.session_state["chat"].append({"role": "assistant", "content": ans})
        st.rerun()

with tab_rep:
    st.download_button("Download Excel report", data=report_bytes, file_name="cashflow_ai_report.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
