"""
CashFlow AI (cash-flow planning dashboard)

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
  8. Streamlit user interface & SVG logo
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


# =====================================================================
# 2. DATA VALIDATION
# =====================================================================
def clean_table(key, raw):
    """Validate one uploaded table. Returns (clean_dataframe_or_None, [(level, message), ...])."""
    sch, msgs = SCHEMAS[key], []
    label = sch["label"]
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing = [c for c in sch["cols"] if c not in df.columns]
    if missing:
        return None, [("error", f"{label}: missing required column(s): {', '.join(missing)}. "
                                f"Please add them and upload again.")]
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
    drop(df[sch["dates"]].isna().any(axis=1), "because a date is invalid (please use YYYY-MM-DD)")
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    drop(df["amount"].isna() | (df["amount"] <= 0), "because the amount is not a positive number")
    drop(df.duplicated(subset=[sch["id"]], keep="first"),
         f"because {sch['id']} is duplicated (first occurrence kept)")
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
    # Excel/CSV imports can preserve monetary columns as strings. Convert both
    # sides explicitly before any subtraction or cumulative-payment arithmetic.
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce").fillna(0.0).astype(float)
    p["amount"] = pd.to_numeric(p["amount"], errors="coerce").fillna(0.0).astype(float)
    d["paid"] = d["doc_id"].map(p.groupby("doc_id")["amount"].sum()).fillna(0.0).astype(float)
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


# =====================================================================
# 4. XGBOOST FORECAST ENGINE (machine learning only, no rule-based forecasting)
# =====================================================================
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
from sklearn.ensemble import HistGradientBoostingRegressor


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


def plan_actions(m, fc, path, threshold, cur):
    """Turns the forecast into steps: money to arrange, bills to delay, retailers to chase."""
    if fc is None:
        fc = pd.DataFrame({"Week": ["W1"], "Week start": [m["asof"]], "Closing cash": [threshold + 1.0], "Shortage?": [False]})
        path = pd.DataFrame({"P10": [threshold + 1.0]})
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


# =====================================================================
# 4B. UNIFIED FORECAST ENGINE (one source of truth)
# =====================================================================
try:
    import statsmodels.api as sm
except ImportError:
    sm = None

H, TOL, MIN_MONTHS = 13, 1.0, 6.0
GATE_MSG = "WARNING: Your data is not enough for forecasting and better results. Please upload at least 6 months of historical data."
INK, TEAL, CORAL, GOLD, PALE = "#082326", "#0f766e", "#b42318", "#c88200", "#b7d8d3"
DAY = pd.Timedelta(days=1)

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


def _force_numpy_float(series, index=None):
    """Return a NumPy-backed float64 Series, never an Arrow string/decimal array."""
    numeric = pd.to_numeric(series.astype("string").str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    return pd.Series(values, index=series.index if index is None else index, dtype="float64")


def doc_state(docs, pays, o):
    d = docs[docs["date"] <= o].copy()
    p = pays[(pays["date"] <= o) & pays["ref"].isin(d["id"])].sort_values("date").copy()

    # Convert every operand involved in balance arithmetic to NumPy-backed float64.
    # This specifically prevents Arrow large_string - double errors on Streamlit Cloud.
    d["amount"] = _force_numpy_float(d["amount"]).fillna(0.0)
    p["amount"] = _force_numpy_float(p["amount"]).fillna(0.0)

    # Use ordinary Python dictionaries for lookups. Pandas 3.x may try to
    # coerce a datetime-valued Series mapper to float64 when mapping Arrow arrays.
    paid_by_ref = p.groupby("ref")["amount"].sum().to_dict()
    paid_values = [float(paid_by_ref.get(ref, 0.0) or 0.0)
                   for ref in d["id"].astype(object).tolist()]
    d["paid"] = pd.Series(paid_values, index=d.index, dtype="float64")
    d["bal"] = pd.Series(
        d["amount"].to_numpy(dtype=np.float64) - d["paid"].to_numpy(dtype=np.float64),
        index=d.index, dtype="float64"
    ).clip(lower=0.0)

    p["cum"] = _force_numpy_float(p.groupby("ref")["amount"].cumsum()).fillna(0.0)
    total_by_id = d.set_index("id")["amount"].to_dict()
    total_values = [float(total_by_id.get(ref, np.nan))
                    for ref in p["ref"].astype(object).tolist()]
    p["tot"] = pd.Series(total_values, index=p.index, dtype="float64")

    # Compare plain float64 arrays so Arrow cannot dispatch arithmetic on strings.
    complete = p["cum"].to_numpy(dtype=np.float64) >= (
        p["tot"].to_numpy(dtype=np.float64) - float(TOL)
    )
    done = p.loc[complete].groupby("ref")["date"].min().to_dict()
    settled_values = [done.get(ref, pd.NaT) for ref in d["id"].astype(object).tolist()]
    d["settled"] = pd.to_datetime(pd.Series(settled_values, index=d.index))
    d["is_open"] = d["bal"] > TOL
    d["overdue"] = np.where(d["is_open"], (o - d["due"]).dt.days.clip(lower=0), 0)
    return d


def delay_table(d):
    s = d[d["settled"].notna() & (d["due"] > d["date"])].assign(delay=lambda x: (x["settled"] - x["due"]).dt.days)
    g = s.groupby("party")["delay"]
    return pd.DataFrame({"med": g.median(), "q25": g.quantile(.25), "q75": g.quantile(.75), "q90": g.quantile(.9), "n": g.size()}), s


def _norm(s):
    return s / s.max() if len(s) and s.max() > 0 else s * 0


def compute_party_priorities(data, asof):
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


def _samples(d):
    s = d[d["settled"].notna() & (d["due"] > d["date"])]
    dl = (s["settled"] - s["due"]).dt.days
    return {p: g.to_numpy() for p, g in dl.groupby(s["party"])}, (dl.to_numpy() if len(dl) else np.array([0]))


def _spread(open_docs, by, gl, o, D):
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
        if len(g) >= 3 and g["date"].diff().dt.days.median() >= 25:
            out += (days.day == min(int(g["date"].dt.day.median()), 28)) * float(g["amount"].tail(3).median())
        else:
            out += g.loc[g["date"] > o - 56 * DAY, "amount"].sum() / 56
    return out


def origin_ctx(data, o):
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
    dates = pd.DatetimeIndex([asof + 7 * h * DAY for h in range(1, H + 1)])
    c0 = C[N - 1]
    metrics = None
    if len(oof):
        e = np.abs(err)
        metrics = dict(mae=float(e.mean()), rmse=float(np.sqrt((err ** 2).mean())), smape=float(100 * np.mean(2 * e / (np.abs(oof["y"]) + np.abs(oof["E"]) + 1.0))),
                       n=int(len(oof)), origins=int(oof["i"].nunique()), by_comp={k: float((oof["y"] - oof[k]).abs().mean()) for k in "ABC" if oof[k].notna().any()})
    return dict(asof=asof, opening=float(opening), dates=dates, net=E, sims=sims, a_in=c0["a_in"], a_out=c0["a_out"], a_net=c0["a_net"],
                in_d=c0["in_d"], out_d=c0["out_d"], oof=oof, metrics=metrics, weights=w, comp=comp, sarimax_ok=ok_c, weeks=N,
                turnover=float((W["inn"] + W["out"]).tail(8).mean()))


def _lay(fig, h=290, **kw):
    fig.update_layout(template="none", height=h, margin=dict(l=46, r=10, t=26, b=30), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=11, color=INK), legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10.5)),
                      xaxis=dict(automargin=True, gridcolor="#e4ecee", tickfont=dict(size=10.5, color=INK)),
                      yaxis=dict(automargin=True, gridcolor="#e4ecee", tickfont=dict(size=10.5, color=INK)))
    fig.update_layout(**kw)
    return fig


def _bubble(df, x, y, size, title, xt, yt, xline=None, yline=None):
    col = {"Visit now": CORAL, "Phone follow-up": GOLD, "Watch closely": "#2b4c7e", "Routine": TEAL}
    f = go.Figure()
    for q, g in (df.groupby("quadrant") if "quadrant" in df else [("All", df)]):
        f.add_scatter(x=g[x], y=g[y], mode="markers+text", name=q, text=g["party"].str[:14], textposition="top center",
                      marker=dict(size=g[size].clip(lower=4), sizemode="area", sizeref=2 * max(df[size].max(), 1) / 36 ** 2, color=col.get(q, TEAL), opacity=.8, line=dict(width=1, color="#fff")),
                      hovertemplate="%{text}<br>" + xt + ": %{x:.0f}<br>" + yt + ": %{y:,.0f}<extra></extra>")
    if xline is not None:
        f.add_vline(x=xline, line_dash="dot", line_color="#5c7579")
    if yline is not None:
        f.add_hline(y=yline, line_dash="dot", line_color="#5c7579")
    return _lay(f, 300, xaxis_title=xt, yaxis_title=yt, title=dict(text=title, font=dict(size=12.5, color=INK)))


def fig_bars(df, score, color, title):
    d = df.head(8).iloc[::-1]
    f = go.Figure(go.Bar(y=d["party"].str[:22], x=d[score], orientation="h", marker_color=color, text=[f"{v:.0f}" for v in d[score]], textposition="outside", textfont=dict(size=10.5, color=INK)))
    return _lay(f, 300, title=dict(text=title, font=dict(size=12.5, color=INK)), xaxis_title="Priority score (0-100)", xaxis_range=[0, 115])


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
    f.add_scatter(x=x, y=mk(res["cash"]), mode="lines+markers", name="Projected cash", line=dict(color=TEAL, width=2.5), hovertemplate="%{x|%d %b}<br>Cash %{y:,.0f}<extra></extra>")
    f.add_hline(y=0, line_color="#5c7579", line_width=1)
    if buffer > 0:
        f.add_hline(y=buffer, line_color=CORAL, line_dash="dash", annotation_text="Minimum buffer", annotation_position="top left")
    m = res["prob"] >= 0.2
    if m.any():
        f.add_scatter(x=res["dates"][m], y=res["cash"][m], mode="markers", name="Shortage risk (20%+ chance)", customdata=res["prob"][m] * 100,
                      marker=dict(size=12, symbol="diamond", color=np.where(res["prob"][m] >= .5, CORAL, GOLD), line=dict(width=1, color="#fff")),
                      hovertemplate="%{x|%d %b}<br>Chance below buffer %{customdata:.0f}%<extra></extra>")
    v["forecast"] = _lay(f, 320, title=dict(text="13-week cash forecast", font=dict(size=12.5, color=INK)))
    d = res["daily"].head(28)
    mon0 = d["Date"].iloc[0] - d["Date"].iloc[0].weekday() * DAY
    col, row = ((d["Date"] - mon0).dt.days // 7).to_numpy(), d["Date"].dt.weekday.to_numpy()
    z, t = np.full((7, col.max() + 1), np.nan), np.full((7, col.max() + 1), "", dtype=object)
    for c_, r_, dt_, n_ in zip(col, row, d["Date"], d["Net"]):
        z[r_, c_], t[r_, c_] = n_, f"{dt_:%a %d %b}<br>Net {n_:,.0f}"
    lim = float(np.nanmax(np.abs(z))) or 1.0
    h = go.Figure(go.Heatmap(z=z, text=t, hovertemplate="%{text}<extra></extra>", x=[f"Week of {mon0 + 7 * k * DAY:%d %b}" for k in range(z.shape[1])],
                             y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], zmin=-lim, zmax=lim, zmid=0, xgap=3, ygap=3,
                             colorscale=[[0, CORAL], [.5, "#f3efe6"], [1, TEAL]], colorbar=dict(thickness=9, len=.8)))
    v["heat"] = _lay(h, 260, title=dict(text="Next 28 days: daily net cash (green surplus, red deficit)", font=dict(size=12.5, color=INK)), yaxis=dict(autorange="reversed"))
    lab = [f"{d:%d %b}" for d in res["dates"]]
    s_ = go.Figure([go.Bar(x=lab, y=res["inflow"], name="Expected in", marker_color=TEAL), go.Bar(x=lab, y=-res["outflow"], name="Expected out", marker_color=CORAL)])
    s_.add_scatter(x=lab, y=res["net"], name="Unified net forecast", mode="lines+markers", line=dict(color=INK, width=2))
    v["stress"] = _lay(s_, 290, barmode="relative", title=dict(text="Weekly inflow vs outflow stress", font=dict(size=12.5, color=INK)))
    return v


def render_auto_summary(cur, opening, months, gated, prio, res, buffer):
    e, L = htmllib.escape, []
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

def build_roman_urdu_summary(cur, opening, months, gated, prio, res, buffer, m, act):
    """Create a detailed, plain-language Roman Urdu summary from calculated figures only."""
    def amount(v):
        return f"{cur} {float(v):,.0f}"

    parts = [
        f"Is waqt business ka opening cash balance {amount(opening)} hai. Uploaded records taqreeban {months:.1f} mahino ka data cover karte hain."
    ]

    rec = m["rec"]
    pay = m["pay"]
    parts.append(
        f"Customers se total {amount(rec['total'])} ki sales invoices issue hui hain, jin mein se {amount(rec['paid'])} receive ho chuke hain aur {amount(rec['outstanding'])} abhi receive hona baqi hai. Is outstanding amount mein {amount(rec['overdue'])} overdue hai, jabke {amount(rec['current'])} abhi due date ke andar hai."
    )
    parts.append(
        f"Suppliers ki taraf total {amount(pay['total'])} ke bills record hue hain. In mein se {amount(pay['paid'])} pay kiye ja chuke hain aur {amount(pay['outstanding'])} ki payment baqi hai. Is payable amount mein {amount(pay['overdue'])} overdue hai."
    )

    if len(prio["ret"]):
        top_receivable = float(prio["ret"].head(3)["balance"].sum())
        parts.append(
            f"Collection ke hawale se sab se pehle un customers par follow-up karna munasib hai jin ki payments sab se zyada pending hain. Top 3 pending customer balances ka majmooa {amount(top_receivable)} hai. Regular follow-up aur payment ki confirmed date lena cash recovery ko behtar bana sakta hai."
        )
    else:
        parts.append("Filhal kisi customer ka overdue balance report nahi hua, is liye routine collection follow-up jari rakhein.")

    if len(prio["sup"]):
        top_payable = float(prio["sup"].head(3)["balance"].sum())
        parts.append(
            f"Supplier payments ke liye due dates aur available cash ko saath dekhna zaroori hai. Sab se zyada urgent top 3 supplier balances ka majmooa {amount(top_payable)} hai. Payment schedule banate waqt overdue bills aur qareeb aati due dates ko pehle check karein."
        )

    if gated:
        parts.append(
            "Forecast abhi available nahi hai kyun ke historical data 6 mahine se kam hai. Is liye filhal cash ki future position ko confirmed prediction na samjhein. Behtar forecast ke liye kam az kam 6 mahine ka mukammal aur saaf transaction record upload karein."
        )
    elif res is not None:
        low_idx = int(np.argmin(res["cash"]))
        lowest = float(res["cash"][low_idx])
        low_date = res["dates"][low_idx]
        chance = float(res["prob"][low_idx]) * 100
        if act["need"] > 0:
            parts.append(
                f"Agley 13 hafton ke forecast ke mutabiq cash ki sab se kam expected position {amount(lowest)} hai, jo {low_date:%d %b %Y} wali week mein aa sakti hai. Minimum cash limit {amount(buffer)} ke muqablay mein taqreeban {amount(act['need'])} ka gap ban sakta hai. Is liye overdue customer payments jaldi recover karna, ghair zaroori kharch control karna aur suppliers ke saath payment dates pehle se discuss karna zaroori hai. Model ke mutabiq minimum limit se neeche jane ka estimated chance is lowest point par {chance:.0f}% hai."
            )
        else:
            parts.append(
                f"Agley 13 hafton mein sab se kam expected cash {amount(lowest)} hai, jo {low_date:%d %b %Y} wali week mein aa sakta hai. Yeh aap ki minimum cash limit {amount(buffer)} se upar rehne ka estimate hai. Phir bhi customer collections ko waqt par follow karein aur supplier payments ko planned dates ke mutabiq rakhein. Is estimate ko guarantee ke bajaye planning guide samjhein."
            )
        parts.append(
            "Behtareen practical decision yeh hai ke rozana cash received aur cash paid ka record update rakha jaye, overdue invoices par priority follow-up ho, aur bari supplier payments se pehle aglay chand hafton ka cash balance check kiya jaye."
        )
    return " ".join(parts)



def to_canon(d):
    rn = lambda k, mp: d[k].rename(columns=mp)
    return {"sales": rn("sales", {"invoice_id": "id", "retailer": "party", "invoice_date": "date", "due_date": "due"})[CANON["sales"]],
            "cust_pay": rn("cust_pay", {"payment_id": "id", "invoice_id": "ref", "payment_date": "date"})[CANON["cust_pay"]],
            "bills": rn("bills", {"bill_id": "id", "supplier": "party", "bill_date": "date", "due_date": "due"})[CANON["bills"]],
            "sup_pay": rn("sup_pay", {"payment_id": "id", "bill_id": "ref", "payment_date": "date"})[CANON["sup_pay"]],
            "expenses": rn("expenses", {"expense_id": "id"})[CANON["expenses"]]}


def enforce_legacy_types(tables):
    """Last-line type guard for all five uploaded/demo tables before calculations."""
    fixed = {}
    for key, schema in SCHEMAS.items():
        frame = tables.get(key)
        if frame is None:
            frame = legacy_empty(key)
        frame = frame.copy()
        for col in schema["dates"]:
            if col in frame.columns:
                frame[col] = pd.to_datetime(frame[col], errors="coerce", format="mixed").dt.normalize()
        if "amount" in frame.columns:
            # Handles numeric values, comma-formatted strings and currency text.
            frame["amount"] = pd.to_numeric(
                frame["amount"].astype("string").str.replace(r"[^0-9.\-]", "", regex=True),
                errors="coerce"
            ).fillna(0.0).astype("float64")
        fixed[key] = frame
    return fixed


def enforce_canonical_types(tables):
    """Ensure canonical calculation columns are true datetime/float dtypes."""
    fixed = {}
    for key, frame in tables.items():
        frame = frame.copy()
        for col in ("date", "due"):
            if col in frame.columns:
                frame[col] = pd.to_datetime(frame[col], errors="coerce", format="mixed").dt.normalize()
        if "amount" in frame.columns:
            frame["amount"] = pd.to_numeric(
                frame["amount"].astype("string").str.replace(r"[^0-9.\-]", "", regex=True),
                errors="coerce"
            ).fillna(0.0).astype("float64")
        fixed[key] = frame
    return fixed


def to_legacy(c):
    sp, bp = c["sales"].set_index("id")["party"], c["bills"].set_index("id")["party"]
    cp = c["cust_pay"].assign(retailer=lambda x: x["ref"].map(sp)).rename(columns={"id": "payment_id", "ref": "invoice_id", "date": "payment_date"})
    spy = c["sup_pay"].assign(supplier=lambda x: x["ref"].map(bp)).rename(columns={"id": "payment_id", "ref": "bill_id", "date": "payment_date"})
    return {"sales": c["sales"].rename(columns={"id": "invoice_id", "party": "retailer", "date": "invoice_date", "due": "due_date"})[SCHEMAS["sales"]["cols"]],
            "cust_pay": cp[SCHEMAS["cust_pay"]["cols"]],
            "bills": c["bills"].rename(columns={"id": "bill_id", "party": "supplier", "date": "bill_date", "due": "due_date"})[SCHEMAS["bills"]["cols"]],
            "sup_pay": spy[SCHEMAS["sup_pay"]["cols"]],
            "expenses": c["expenses"].rename(columns={"id": "expense_id"})[SCHEMAS["expenses"]["cols"]]}


def legacy_empty(k):
    sch = SCHEMAS[k]
    return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c in sch["dates"] else "float64" if c == "amount" else "object") for c in sch["cols"]})


def known_arrays(k, asof):
    kin, kout = np.zeros(7 * H), np.zeros(7 * H)
    k = k.copy()
    k["Amount"] = pd.to_numeric(k["Amount"], errors="coerce")
    for x in k.dropna(subset=["Date", "Amount"]).itertuples():
        i = (pd.Timestamp(x.Date).normalize() - asof).days - 1
        if 0 <= i < 7 * H and x.Amount > 0:
            (kin if x.Type == "Money in" else kout)[i] += float(x.Amount)
    return kin, kout


def forecast_views(base, opening, buffer, known):
    r, op, E = dict(base), float(opening), base["net"]
    kin, kout = known
    wk = lambda a: a.reshape(H, 7).sum(1)
    adj = E - base["a_net"]
    inflow, outflow = base["a_in"] + np.clip(adj, 0, None) + wk(kin), base["a_out"] + np.clip(-adj, 0, None) + wk(kout)
    net = inflow - outflow
    cash = op + np.cumsum(net)
    path = op + np.cumsum(net[None, :] + base["sims"], axis=1)
    p10, p90, prob = np.percentile(path, 10, axis=0), np.percentile(path, 90, axis=0), (path < buffer).mean(0)
    ad = np.repeat(adj / 7, 7)
    din, dout = base["in_d"] + np.clip(ad, 0, None) + kin, base["out_d"] + np.clip(-ad, 0, None) + kout
    dcl = op + np.cumsum(din - dout)
    x, xw = np.arange(1, 7 * H + 1), np.arange(0, H + 1) * 7
    lo, hi = np.interp(x, xw, np.r_[0.0, p10 - cash]), np.interp(x, xw, np.r_[0.0, p90 - cash])
    pr = np.interp(x, xw, np.r_[float(op < buffer), prob])
    daily = pd.DataFrame({"Date": [base["asof"] + int(d) * DAY for d in x], "Inflows": din, "Outflows": dout, "Net": din - dout,
                          "Closing cash": dcl, "P10": dcl + lo, "P90": dcl + hi, "Chance %": 100 * pr})
    mt = base["metrics"]
    r.update(opening=op, inflow=inflow, outflow=outflow, net=net, cash=cash, p10=p10, p90=p90, prob=prob, daily=daily,
             acc=None if mt is None else max(0.0, 100 * (1 - mt["mae"] / max(base["turnover"], 1.0))))
    return r


def engine_frames(res, threshold):
    lab = [f"W{i}" for i in range(1, H + 1)]
    fc = pd.DataFrame({"Week": lab, "Week start": res["dates"] - 6 * DAY, "Total inflows": res["inflow"], "Total outflows": res["outflow"],
                       "Net cash flow": res["net"], "Closing cash": res["cash"], "Shortage?": res["cash"] < threshold})
    path = pd.DataFrame({"Week": lab, "Inflow": res["inflow"], "Outflow": res["outflow"], "Net": res["net"], "Closing": res["cash"],
                         "P10": res["p10"], "P90": res["p90"], "Chance": 100 * res["prob"]})
    oof, rows = res["oof"], []
    for name, lo, hi in (("Weeks 1-2 ahead", 1, 2), ("Weeks 3-4 ahead", 3, 4), ("Weeks 5-8 ahead", 5, 8), ("Weeks 9-13 ahead", 9, 13)):
        g = oof[(oof["h"] >= lo) & (oof["h"] <= hi)] if len(oof) else oof
        if len(g):
            mae = float((g["y"] - g["E"]).abs().mean())
            rows.append({"Model": name, "Accuracy %": max(0.0, 100 * (1 - mae / max(res["turnover"], 1.0))), "Avg weekly miss": mae, "Tests": len(g)})
    return dict(best="Unified engine", acc=res["acc"], tbl=pd.DataFrame(rows, columns=["Model", "Accuracy %", "Avg weekly miss", "Tests"]),
                path=path, fc=fc, dd=res["daily"], detail=oof, metrics=res["metrics"])


def trust_level(res, months):
    mt, acc, pts, why = res["metrics"], res["acc"], 0, []
    if months >= 12:
        pts += 1
        why.append(f"Good: {months:.0f} months of history.")
    else:
        why.append(f"Limited history: {months:.1f} months. 12 months or more is better because seasons and festivals repeat yearly.")
    if mt is None:
        why.append("Walk-forward validation could not run yet: too little history.")
    else:
        if acc >= 70:
            pts += 1
            why.append(f"Good: walk-forward accuracy {acc:.0f}% (average weekly miss {mt['mae']:,.0f} against {res['turnover']:,.0f} of weekly money moved).")
        else:
            why.append(f"Walk-forward accuracy is only {acc:.0f}%.")
        if mt["n"] >= 60:
            pts += 1
            why.append(f"Good: {mt['n']} out-of-fold test forecasts behind the ranges.")
        else:
            why.append(f"Only {mt['n']} out-of-fold test forecasts, so the ranges are rough.")
    if not res["sarimax_ok"]:
        why.append("The seasonal model fell back to calendar averages.")
    return ("High" if pts >= 3 else "Medium" if pts == 2 else "Low"), why


def build_context(c):
    m, ml, r, p = c["m"], c["ml"], c["m"]["rec"], c["m"]["pay"]
    L = [f"[Workspace] Business: {c['biz']}. Currency: {c['cur']}. As-of date: {m['asof']:%Y-%m-%d}. Opening cash: {c['opening']:,.0f}. Minimum cash: {c['threshold']:,.0f}. "
         f"Data type: {'SYNTHETIC demo data (not real)' if c['synthetic'] else 'user-uploaded data'}.",
         f"[Receivables] Invoiced {r['total']:,.0f}; received {r['paid']:,.0f}; outstanding {r['outstanding']:,.0f} (current {r['current']:,.0f}, overdue {r['overdue']:,.0f}).",
         "[Ageing of open invoices]\n" + csv_text(c["ageing"]),
         "[Retailer balances]\n" + csv_text(m["ret_bal"][["Retailer", "Outstanding", "Overdue"]], 25),
         f"[Payables] Billed {p['total']:,.0f}; paid {p['paid']:,.0f}; outstanding {p['outstanding']:,.0f} (overdue {p['overdue']:,.0f}).",
         "[Supplier balances]\n" + csv_text(m["sup_bal"][["Supplier", "Outstanding", "Overdue"]])]
    if ml is None:
        L.append("[Forecast] Switched off: less than 6 months of data.")
    else:
        acc = "n/a" if ml["acc"] is None else f"{ml['acc']:.0f}%"
        L += [f"[Forecast] One unified engine (ledger + gradient boosting + seasonal). Walk-forward accuracy: {acc}.",
              "[13-week forecast; Chance = % chance cash closes below minimum]\n" + csv_text(ml["path"][["Week", "Inflow", "Outflow", "Closing", "P10", "P90", "Chance"]]),
              "[28-day forecast]\n" + csv_text(c["dd"][["Date", "Inflows", "Outflows", "Closing cash", "Chance %"]]), "[Accuracy by horizon]\n" + csv_text(ml["tbl"])]
    return "\n\n".join(L + [c.get("extra", "")])


def build_report(c):
    m, ml, r, p = c["m"], c["ml"], c["m"]["rec"], c["m"]["pay"]
    rows = [("Business", c["biz"]), ("Currency", c["cur"]), ("As-of date", f"{m['asof']:%Y-%m-%d}"),
            ("Data type", "SYNTHETIC demo data - not real" if c["synthetic"] else "User-uploaded data"), ("Opening cash", c["opening"]), ("Minimum cash", c["threshold"]),
            ("Receivables: outstanding", r["outstanding"]), ("Receivables: overdue", r["overdue"]), ("Payables: outstanding", p["outstanding"]), ("Payables: overdue", p["overdue"])]
    sheets = {}
    if ml is not None:
        rows += [("Walk-forward accuracy %", "n/a" if ml["acc"] is None else round(ml["acc"], 1)), ("Lowest closing cash (13 weeks)", float(ml["fc"]["Closing cash"].min()))]
        sheets = {"Forecast 13 weeks": tidy(ml["path"].merge(ml["fc"][["Week", "Week start"]], on="Week")), "Forecast 28 days": tidy(c["dd"]), "Accuracy": ml["tbl"]}
    sheets = {"Summary": pd.DataFrame(rows + [("Note", DISCLAIMER)], columns=["Item", "Value"]), **sheets,
              "Collect first": tidy(c["act"]["collect"]), "Delay bills": tidy(c["act"]["defer"]),
              "Receivables": tidy(inv_view(m["open_inv"])), "Retailer Balances": m["ret_bal"], "Payables": tidy(bill_view(m["open_bills"])), "Supplier Balances": m["sup_bal"],
              "Macro news": pd.DataFrame(c["mc"]["news"], columns=["Source", "Headline", "Signal", "Link"])}
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(60, max(len(str(x.value)) if x.value is not None else 0 for x in col) + 2)
    return buf.getvalue()


def build_pdf_report(c):
    """Create a compact executive PDF from the same calculated dashboard context."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    m, ml = c["m"], c["ml"]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=16*mm, leftMargin=16*mm, topMargin=15*mm, bottomMargin=15*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CFTitle", parent=styles["Title"], textColor=colors.HexColor("#152746"), fontSize=20, spaceAfter=5))
    story = [Paragraph("CashFlow AI | Finance Control Centre", styles["CFTitle"]),
             Paragraph(f"{htmllib.escape(str(c['biz']))} &nbsp; | &nbsp; As of {m['asof']:%d %b %Y} &nbsp; | &nbsp; Currency: {htmllib.escape(str(c['cur']))}", styles["Normal"]), Spacer(1, 8*mm)]
    summary = [["Executive measure", "Value"], ["Opening cash", f"{c['cur']} {c['opening']:,.0f}"],
               ["Minimum cash threshold", f"{c['cur']} {c['threshold']:,.0f}"],
               ["Receivables outstanding", f"{c['cur']} {m['rec']['outstanding']:,.0f}"],
               ["Receivables overdue", f"{c['cur']} {m['rec']['overdue']:,.0f}"],
               ["Payables outstanding", f"{c['cur']} {m['pay']['outstanding']:,.0f}"],
               ["Payables overdue", f"{c['cur']} {m['pay']['overdue']:,.0f}"]]
    if ml is not None:
        summary += [["13-week lowest closing cash", f"{c['cur']} {ml['fc']['Closing cash'].min():,.0f}"],
                    ["Weeks below minimum cash", str(int((ml['fc']['Closing cash'] < c['threshold']).sum())) + " of 13"]]
    t = Table(summary, colWidths=[95*mm, 75*mm], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#152746")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                           ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#d8e0ed")),
                           ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f3f6fb")]),
                           ("PADDING",(0,0),(-1,-1),7)]))
    story += [Paragraph("Executive snapshot", styles["Heading2"]), t, Spacer(1, 7*mm)]
    if ml is not None:
        story.append(Paragraph("13-week cash forecast", styles["Heading2"]))
        rows = [["Week", "Inflow", "Outflow", "Closing cash"]]
        for _, row in ml["fc"].iterrows():
            rows.append([str(row["Week"]), f"{row.get('Total inflows', row.get('Inflows', 0)):,.0f}",
                         f"{row.get('Total outflows', row.get('Outflows', 0)):,.0f}", f"{row['Closing cash']:,.0f}"])
        ft = Table(rows, colWidths=[25*mm, 45*mm, 45*mm, 55*mm], repeatRows=1)
        ft.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#315fd0")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#d8e0ed")),("FONTSIZE",(0,0),(-1,-1),8),
                                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f3f6fb")]),("PADDING",(0,0),(-1,-1),5)]))
        story += [ft, Spacer(1, 5*mm)]
    story.append(Paragraph("Decision-support estimate only. Forecast accuracy depends on the quality and history of uploaded records.", styles["Italic"]))
    doc.build(story)
    return buf.getvalue()


def load_sample():
    today = date.today()
    st.session_state.update(sample=make_sample(today), synthetic=True, confirmed=True, asof=today, chat=[], insights="",
                            opening_cash=2_000_000.0, min_cash=1_000_000.0, known_df=empty_known(),
                            biz_name="Demo Distributors (SYNTHETIC)", currency="PKR")


# =====================================================================
# 5. SYNTHETIC SAMPLE DATA
# =====================================================================
def make_sample(today):
    rng = np.random.default_rng(42)
    today = pd.Timestamp(today).normalize()
    start = today - pd.Timedelta(days=182)
    day = lambda n: pd.Timedelta(days=int(n))

    names = ["Al-Noor General Store", "Bismillah Kiryana", "Madina Traders", "Rehman Mart", "Lahore Fresh Mart",
             "Gulshan Super Store", "Khan Brothers", "Punjab Wholesale Hub", "Star Kiryana", "City Mart Demo",
             "Zamzam Traders", "Hafeez Store", "Ali Baba Mart", "Faisal Super Mart", "Pak Grocery Demo",
             "Sunrise Retail", "Malik & Sons", "Taj Kiryana", "Noman Traders (new)", "Saeed Mart (new)"]
    prof = []
    for i in range(20):
        if i < 8:
            prof.append((15 if i % 2 else 30, rng.uniform(0, 3), 2.5, rng.uniform(0.6, 1.6)))
        elif i < 15:
            prof.append((30, rng.uniform(8, 14), 5, rng.uniform(0.8, 1.8)))
        else:
            prof.append((30, rng.uniform(25, 38), 9, rng.uniform(1.2, 2.2)))

    inv, cpay = [], []
    for i, name in enumerate(names):
        terms, mu, sd, size = prof[i]
        for wk in range(22 if i >= 18 else 0, 26):
            if rng.random() > 0.5:
                continue
            d = start + day(7 * wk + rng.integers(0, 7))
            if d > today:
                continue
            amt = float(round(rng.lognormal(np.log(380000 * size), 0.35), -2))
            iid = f"INV-{len(inv) + 1:04d}"
            if rng.random() < 0.25:
                inv.append((iid, name, d, d, amt))
                cpay.append((f"RCP-{len(cpay) + 1:04d}", iid, name, d, amt))
                continue
            due = d + day(terms)
            drift = wk * 0.9 if i in (2, 5) else 0
            pay_day = due + day(max(-3, round(rng.normal(mu + drift, sd))))
            inv.append((iid, name, d, due, amt))
            if rng.random() < 0.3:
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
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                          headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                          json={"model": GROQ_MODEL, "temperature": 0.2, "max_tokens": max_tokens,
                                "messages": [{"role": "system", "content": system_prompt}] + messages},
                          timeout=60)
        if r.status_code != 200:
            return (f"AI service error ({r.status_code}): {r.text[:300]} - check your API key and the model name "
                    f"(GROQ_MODEL at the top of app_new.py).")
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
# 8. STREAMLIT USER INTERFACE & VECTOR LOGO (NO EXTERNAL IMAGE FILE)
# =====================================================================
def cashflow_logo_svg(size: int = 40) -> str:
    """Pure vector SVG recreation of the 4-quadrant geometric emblem."""
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="{size}" height="{size}" role="img" aria-label="CashFlow AI">
  <defs>
    <linearGradient id="cf-teal" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#35b3a6"/>
      <stop offset="55%" stop-color="#148078"/>
      <stop offset="100%" stop-color="#0b4f4a"/>
    </linearGradient>
    <linearGradient id="cf-edge" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#5ad1c4"/>
      <stop offset="100%" stop-color="#083b37"/>
    </linearGradient>
  </defs>
  <g fill="none" stroke="url(#cf-teal)" stroke-width="11" stroke-linecap="butt" stroke-linejoin="round">
    <path d="M 92 92 L 92 22 A 78 78 0 0 0 22 92 Z" stroke="url(#cf-edge)"/>
    <path d="M 92 70 A 28 28 0 0 0 70 92"/>
    <path d="M 92 48 A 50 50 0 0 0 48 92"/>
    <path d="M 108 92 L 108 22 A 78 78 0 0 1 178 92 Z" stroke="url(#cf-edge)"/>
    <path d="M 108 70 A 28 28 0 0 1 130 92"/>
    <path d="M 108 48 A 50 50 0 0 1 152 92"/>
    <path d="M 92 108 L 92 178 A 78 78 0 0 1 22 108 Z" stroke="url(#cf-edge)"/>
    <path d="M 92 130 A 28 28 0 0 1 70 108"/>
    <path d="M 92 152 A 50 50 0 0 1 48 108"/>
    <path d="M 108 108 L 108 178 A 78 78 0 0 0 178 108 Z" stroke="url(#cf-edge)"/>
    <path d="M 108 130 A 28 28 0 0 0 130 108"/>
    <path d="M 108 152 A 50 50 0 0 0 152 108"/>
  </g>
</svg>
""".strip()


def render_brand_header(subtitle="Know when your money will arrive, when your payments are due, and when your business may run short of cash."):
    svg = cashflow_logo_svg(36)
    st.markdown(
        f"""
<div class="cf-brandbar">
  <div class="cf-brand-left">
    <div class="cf-logo-box">{svg}</div>
    <div>
      <div class="cf-wordmark"><span class="cf-wm-dark">&euro;ashflow</span> <span class="cf-wm-teal">AI</span></div>
      <div class="cf-tagline">{subtitle}</div>
    </div>
  </div>
  <div class="cf-badge">PAKISTAN&nbsp; • &nbsp;SUBCONTINENT&nbsp; • &nbsp;ASIA&nbsp; • &nbsp;GLOBAL</div>
</div>
""",
        unsafe_allow_html=True,
    )


def show(df, money=(), pct=(), dec1=()):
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
    ico = {"warn": "!", "info": "i", "danger": "!", "ok": "&#10003;"}[kind]
    st.markdown(f'<div class="callout {kind}"><div class="c-ico">{ico}</div><div><div class="c-title">{title}</div>'
                f'<div class="c-body">{body}</div></div></div>', unsafe_allow_html=True)


# =====================================================================
# 9. MACRO SIGNALS, ONE-PICTURE DASHBOARD
# =====================================================================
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
    cpi = cpi_override if cpi_override > 0 else mc["cpi"]
    c1 = min(max(cpi, 0) / 30, 1) if cpi is not None else 0.0
    c2 = min(max(mc["dep"] or 0, 0) / 25, 1)
    c3 = mc["neg_share"] / 100 if mc["news"] else 0.0
    return 0.4 * c1 + 0.3 * c2 + 0.3 * c3, cpi


try:
    from plotly.offline import get_plotlyjs_version
    PLOTLY_VER = get_plotlyjs_version()
except Exception:
    PLOTLY_VER = "2.35.2"


def fm(x, cur):
    a = abs(x)
    t = f"{a / 1e6:,.2f}M" if a >= 1e6 else (f"{a / 1e3:,.0f}K" if a >= 1e3 else f"{a:,.0f}")
    return f"{'-' if x < 0 else ''}{cur} {t}"


DASH_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
*{box-sizing:border-box}body{font-family:Inter,Segoe UI,system-ui,sans-serif;background:#f3f6fb;color:#18243b;font-size:12px;padding:5px;margin:0}
header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;background:linear-gradient(110deg,#101d37,#1d3156);color:#fff;padding:15px 18px;border-radius:14px;border:1px solid #263b61;box-shadow:0 5px 18px rgba(17,31,58,.13)}
h1{font-size:18px;font-weight:800;letter-spacing:-.035em}header small{display:block;color:#b9c7df;font-size:11px;margin-top:4px}
header button{font:700 11px Inter,sans-serif;border:1px solid #536a91;background:#263b61;color:#eaf0fb;padding:8px 13px;border-radius:8px;cursor:pointer;margin-left:4px}header button.on{background:#4c72d8;border-color:#7391ec;color:#fff}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:9px;margin:11px 0;background:transparent}
.kpi{background:#fff;padding:13px 14px;border:1px solid #e2e8f2;border-radius:12px;box-shadow:0 3px 12px rgba(20,36,66,.045);min-width:0}
.kpi b{display:block;font-weight:800;color:#74819a;font-size:9px;text-transform:uppercase;letter-spacing:.09em}.kpi .v{font-size:19px;font-weight:800;color:#18243b;margin:7px 0 3px;letter-spacing:-.04em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.kpi small{color:#8490a5;font-size:10px}.kpi.bad{border-top:3px solid #d65b66}.kpi:not(.bad){border-top:3px solid #4c72d8}.bad .v{color:#b83b4c}
.grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:10px}
section{background:#fff;border-radius:13px;padding:12px 13px 7px;min-width:0;border:1px solid #e2e8f2;box-shadow:0 3px 13px rgba(20,36,66,.04)}
h3{font-size:12px;font-weight:800;color:#263550;padding:1px 1px 9px;border-bottom:1px solid #edf0f6;margin:0 0 5px;letter-spacing:-.01em}
.s3{grid-column:span 3}.s4{grid-column:span 4}.s6{grid-column:span 6}.s8{grid-column:span 8}.s12{grid-column:span 12}
ul{list-style:none;padding:3px 2px 5px;margin:0}li{padding:8px 1px;border-bottom:1px solid #edf0f6;font-size:11px;color:#46546d}li:last-child{border-bottom:0}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}.s3,.s4{grid-column:span 6}}
@media(max-width:700px){body{padding:2px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.s3,.s4,.s6,.s8,.s12{grid-column:span 12}header{padding:12px}}
"""


def dash_html(c):
    m, ml, mc, cur, thr, op = c["m"], c["ml"], c["mc"], c["cur"], c["threshold"], c["opening"]
    r, p, path, dd = m["rec"], m["pay"], ml["path"], c["dd"]
    INK, TEAL, CORAL, GOLD, PALE = "#082326", "#0f766e", "#b42318", "#c88200", "#b7d8d3"

    def spec(fig, h, **kw):
        fig.update_layout(template="none", height=h, margin=dict(l=46, r=10, t=24, b=28), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                          font=dict(family="Inter, Segoe UI, sans-serif", size=11, color=INK),
                          legend=dict(orientation="h", x=0, y=1.14, font=dict(size=10)), xaxis=dict(automargin=True, tickfont=dict(size=10, color=INK)),
                          yaxis=dict(automargin=True, gridcolor="#e6eeed", tickfont=dict(size=10, color=INK)))
        fig.update_layout(**kw)
        return json.loads(fig.to_json())

    def period(x, inn, out, close, lo, hi, chance):
        x, inn, out, close = list(x), [float(v) for v in inn], [float(v) for v in out], [float(v) for v in close]
        cash = go.Figure()
        cash.add_scatter(x=x, y=list(hi), line=dict(width=0), showlegend=False, hoverinfo="skip")
        cash.add_scatter(x=x, y=list(lo), line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,.15)", name="Likely range")
        cash.add_scatter(x=x, y=close, name="Expected cash", mode="lines+markers", line=dict(color=TEAL, width=2.5))
        cash.add_scatter(x=x, y=[thr] * len(x), name="Minimum cash", mode="lines", line=dict(color=CORAL, dash="dash"))
        bridge = go.Figure(go.Waterfall(x=["Opening", "Money in", "Money out", "Closing"], measure=["absolute", "relative", "relative", "total"],
                                        y=[op, sum(inn), -sum(out), 0], text=[fm(v, "") for v in (op, sum(inn), -sum(out), close[-1])],
                                        textposition="outside", cliponaxis=False, increasing=dict(marker_color=TEAL),
                                        decreasing=dict(marker_color=CORAL), totals=dict(marker_color=INK)))
        flow = go.Figure([go.Bar(x=x, y=inn, name="Money in", marker_color=TEAL), go.Bar(x=x, y=[-v for v in out], name="Money out", marker_color=CORAL)])
        ch = [round(float(v)) for v in chance]
        risk = go.Figure(go.Bar(x=x, y=ch, marker_color=[CORAL if v >= 50 else GOLD if v >= 20 else TEAL for v in ch]))
        return dict(cash=spec(cash, 260, hovermode="x unified"), bridge=spec(bridge, 260, showlegend=False),
                    flow=spec(flow, 225, barmode="relative"), risk=spec(risk, 225, yaxis=dict(range=[0, 105], ticksuffix="%")))

    weeks = [f"{d:%d %b}" for d in c["fc"]["Week start"]]
    views = {"w": period(weeks, path["Inflow"], path["Outflow"], path["Closing"], path["P10"], path["P90"], path["Chance"]),
             "d": period([f"{d:%d %b}" for d in dd["Date"]], dd["Inflows"], dd["Outflows"], dd["Closing cash"], dd["P10"], dd["P90"], dd["Chance %"])}

    def parties(df, name):
        d = df.head(7).iloc[::-1]
        y = [str(v)[:22] for v in d[name]]
        f = go.Figure([go.Bar(y=y, x=d["Overdue"].tolist(), name="Overdue", orientation="h", marker_color=CORAL),
                       go.Bar(y=y, x=(d["Outstanding"] - d["Overdue"]).tolist(), name="Not yet due", orientation="h", marker_color=PALE)])
        return spec(f, 235, barmode="stack")

    ag, t = c["ageing"], ml["tbl"]
    donut = go.Figure(go.Pie(labels=ag["Days overdue"].astype(str).tolist(), values=ag["Outstanding"].astype(float).tolist(),
                             hole=.66, sort=False, textinfo="label+percent", marker=dict(colors=["#4c72d8", "#6f8fe5", "#e2b24f", "#e17a63", "#bd4658"],
                             line=dict(color="#ffffff", width=3)), hovertemplate="%{label}<br>Outstanding: %{value:,.0f}<br>%{percent}<extra></extra>"))
    donut.update_layout(annotations=[dict(text="AR<br>AGEING", x=.5, y=.5, showarrow=False, font=dict(size=12, color=INK, family="Inter"))])
    timeline = go.Figure()
    oi, ob = m["open_inv"].copy(), m["open_bills"].copy()
    if len(oi):
        timeline.add_scatter(x=oi["due_date"], y=["Customer: " + str(x)[:24] for x in oi["party"]], mode="markers", name="Receivables",
                             marker=dict(size=np.clip(np.sqrt(oi["balance"].astype(float).clip(lower=0)) / 18, 7, 22), color="#4c72d8", opacity=.82),
                             customdata=np.column_stack([oi["balance"].astype(float), oi["days_overdue"].astype(float)]),
                             hovertemplate="%{y}<br>Due: %{x|%d %b %Y}<br>Balance: %{customdata[0]:,.0f}<br>Days overdue: %{customdata[1]:.0f}<extra></extra>")
    if len(ob):
        timeline.add_scatter(x=ob["due_date"], y=["Supplier: " + str(x)[:24] for x in ob["party"]], mode="markers", name="Payables",
                             marker=dict(size=np.clip(np.sqrt(ob["balance"].astype(float).clip(lower=0)) / 18, 7, 22), color="#e17a63", opacity=.82),
                             customdata=np.column_stack([ob["balance"].astype(float), ob["days_overdue"].astype(float)]),
                             hovertemplate="%{y}<br>Due: %{x|%d %b %Y}<br>Balance: %{customdata[0]:,.0f}<br>Days overdue: %{customdata[1]:.0f}<extra></extra>")
    timeline.update_layout(xaxis_title="Due date", yaxis_title="Open document", showlegend=True, legend=dict(orientation="h", y=1.12))
    still = {"ageing": spec(go.Figure(go.Bar(x=ag["Days overdue"].astype(str).tolist(), y=ag["Outstanding"].tolist(),
                                             marker_color=["#4c72d8", "#6f8fe5", "#e2b24f", "#e17a63", "#bd4658"])), 235),
             "age_donut": spec(donut, 255), "timeline": spec(timeline, 300),
             "ret": parties(m["ret_bal"], "Retailer"), "sup": parties(m["sup_bal"], "Supplier")}
    if len(t):
        still["acc"] = spec(go.Figure(go.Bar(y=list(t["Model"]), x=t["Accuracy %"].tolist(), orientation="h", marker_color=TEAL,
                                             text=[f"{v:.0f}%" for v in t["Accuracy %"]])), 235, xaxis=dict(range=[0, 105], automargin=True))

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
    grid = (box("cash", "Cash position and forecast range", 8) + box("bridge", "Cash movement bridge", 4)
            + box("flow", "Inflow, outflow and net movement", 8) + box("risk", "Shortage probability", 4)
            + box("ageing", "Receivables ageing profile", 4) + box("age_donut", "Ageing mix: share of outstanding", 4)
            + box("ret", "Customer exposure by ageing", 4) + box("sup", "Supplier payment exposure", 4)
            + box("timeline", "Receivable and payable due-date timeline", 8)
            + (box("acc", "Forecast accuracy by horizon (%)", 3) if len(t) else '<section class="s3"><h3>Forecast accuracy</h3><ul><li>Needs about 14 weeks of history.</li></ul></section>')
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
    return (f'<html><head><meta charset="utf-8"><script src="https://cdn.plot.ly/plotly-{PLOTLY_VER}.min.js"></script><style>{DASH_CSS}'
f'</style></head><body>'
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
    ser = num.between(20000, 60000)
    out[ser] = pd.Timestamp("1899-12-30") + pd.to_timedelta(num[ser], unit="D")
    rest = ~ser & s.notna()
    if rest.any():
        txt = s[rest].astype(str).str.strip()
        iso = txt.str.match(r"\d{4}-\d{1,2}-\d{1,2}")
        out.loc[txt[iso].index] = pd.to_datetime(txt[iso].str.split(r"[ T]").str[0], format="%Y-%m-%d", errors="coerce")
        txt, best = txt[~iso], None
        for dfirst in (True, False):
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
    pay = pay.copy()
    pay["amount"] = pd.to_numeric(pay["amount"], errors="coerce").fillna(0.0).astype(float)
    docs = docs.copy()
    docs["amount"] = pd.to_numeric(docs["amount"], errors="coerce").fillna(0.0).astype(float)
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
    for k, d in raws.items():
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

    for k, pre in (("sales", "AUTO-INV-"), ("bills", "AUTO-BILL-")):
        d = T[k]
        ok = d["date"].notna() & (d["amount"] > 0)
        miss = ok & d["id"].isna()
        if miss.any():
            g = d[miss].groupby(["party", "date", "due", "amount"], dropna=False).ngroup()
            d.loc[miss, "id"] = pre + (g + 1).map("{:05d}".format)
            L("warning", f"{k}: {int(miss.sum())} row(s) had no ID; keys generated automatically ({g.nunique()} distinct documents)")
    if not typed:
        for pk, dk in (("cust_pay", "sales"), ("sup_pay", "bills")):
            T[pk]["ref"] = T[pk]["ref"].fillna(T[dk]["id"])
            T[pk]["party"] = T[pk]["party"].fillna(T[dk]["party"])

    for k in T:
        d = T[k]
        bad_amt = present[k] & (d["amount"].isna() | (d["amount"] <= 0))
        bad_dt = d["amount"].notna() & (d["amount"] > 0) & d["date"].isna()
        if int(bad_amt.sum()):
            L("warning", f"{FILES[k]}: {int(bad_amt.sum())} row(s) removed (amount zero, negative or unreadable)")
        if int(bad_dt.sum()):
            L("warning", f"{FILES[k]}: {int(bad_dt.sum())} row(s) removed (date unreadable)")
        T[k] = d[d["amount"].notna() & (d["amount"] > 0) & d["date"].notna()].copy()

    for k in ("sales", "bills"):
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
    for k in ("sales", "bills"):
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


st.set_page_config(page_title="CashFlow AI | Finance Control Centre", layout="wide")

pio.templates["cf"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#082326", size=11),
    title=dict(font=dict(size=13, color="#082326")), legend=dict(font=dict(size=10.5)),
    hoverlabel=dict(font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=11)),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    xaxis=dict(gridcolor="#e4ecee", linecolor="#082326", automargin=True, tickfont=dict(color="#082326", size=10)),
    yaxis=dict(gridcolor="#e4ecee", linecolor="#082326", automargin=True, tickfont=dict(color="#082326", size=10)),
    colorway=["#0f766e", "#c88200", "#082326", "#b42318", "#2b4c7e", "#35b3a6"]))
pio.templates.default = "cf"
_plotly_chart = st.plotly_chart
def _pc(fig, *a, **k):
    k.setdefault("theme", None)
    return _plotly_chart(fig, *a, **k)
st.plotly_chart = _pc

# ---- Clean, high-contrast financial dashboard theme
pio.templates["cf"].layout.margin = dict(l=6, r=6, t=28, b=6)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;500;600;700&display=swap');
/* HK MODULAR, HORIZON and Papa Peter are preferred display fonts when installed locally.
   Inter is the readable fallback if those font files are not available. */
@font-face { font-family:'HK MODULAR'; src: local('HK MODULAR'); }
@font-face { font-family:'HORIZON'; src: local('HORIZON'); }
@font-face { font-family:'Papa Peter'; src: local('Papa Peter'); }
@font-face { font-family:'Noori Nastaleeq'; src: local('Noori Nastaleeq'), local('Jameel Noori Nastaleeq'); }
:root { --cf-display:'Manrope','Inter','Segoe UI',sans-serif; --cf-body:'Inter','Segoe UI',system-ui,sans-serif; }
html, body, [class*="css"] { font-family:var(--cf-body) !important; font-size:15px !important; color:#0b1f22 !important; }
[lang="ur"], .urdu, [dir="rtl"] { font-family:'Noori Nastaleeq','Noto Nastaliq Urdu',serif !important; }
.stApp { background:#f4f6f7; color:#0b1f22; }
.block-container { padding:0.65rem 0.85rem 0.9rem !important; max-width:100% !important; }
header[data-testid="stHeader"] { height:2.1rem; background:transparent; }

.cf-brandbar { display:flex; justify-content:space-between; align-items:center; background:#ffffff; border:1px solid #cfd9db; border-left:4px solid #0f766e; border-radius:6px; padding:6px 12px; margin:0 0 6px 0; }
.cf-brand-left { display:flex; align-items:center; gap:10px; }
.cf-logo-box { display:flex; align-items:center; justify-content:center; width:38px; height:38px; flex-shrink:0; }
.cf-wordmark { font-family:var(--cf-display); font-size:1.55rem; font-weight:800; line-height:1.1; letter-spacing:-0.02em; }
.cf-wm-dark { color:#064e4b; }
.cf-wm-teal { color:#0d9488; }
.cf-tagline { font-size:0.9rem; color:#2b474b; margin-top:1px; font-weight:500; }
.cf-badge { font-size:0.66rem; font-weight:700; letter-spacing:0.06em; color:#064e4b; background:#e3f3f1; border:1px solid #a8d8d2; padding:3px 8px; border-radius:4px; white-space:nowrap; }

.stApp h1 { font-family:var(--cf-display); font-size:1.65rem !important; font-weight:700; color:#082326; margin:0 !important; padding:0 !important; }
.stApp h2 { font-family:var(--cf-display); font-size:1.35rem !important; font-weight:700; color:#082326; margin:0.3rem 0 0.15rem !important; }
.stApp h3 { font-family:var(--cf-display); font-size:1.12rem !important; font-weight:700; color:#082326; margin:0.2rem 0 0.1rem !important; }
.stApp p, .stApp li, .stApp label, .stCaption { color:#0b1f22 !important; font-size:0.94rem !important; line-height:1.55 !important; }
.stCaption, small { color:#2f4c50 !important; }

section[data-testid="stSidebar"] { background:#082326; min-width:230px !important; max-width:250px !important; }
section[data-testid="stSidebar"] > div { padding:0.65rem 0.7rem !important; }
section[data-testid="stSidebar"] :is(h1,h2,h3,label,p,span,small,div) { color:#f2f8f7 !important; font-size:0.9rem !important; line-height:1.45 !important; }
section[data-testid="stSidebar"] input { color:#082326 !important; background:#ffffff !important; font-size:0.9rem !important; padding:6px 8px !important; }
section[data-testid="stSidebar"] hr { margin:0.45rem 0 !important; border-color:#1e4a4f !important; }

div[data-baseweb="tab-list"] { gap:4px; margin-bottom:4px; border-bottom:1px solid #cfd9db; }
button[data-baseweb="tab"] { padding:4px 9px !important; }
button[data-baseweb="tab"] p { color:#234044 !important; font-weight:600 !important; font-size:0.9rem !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color:#064e4b !important; font-weight:700 !important; }
div[data-baseweb="tab-highlight"] { background:#0f766e !important; height:2px !important; }

div[data-testid="stMetric"] { background:#ffffff; border:1px solid #cfd9db; border-radius:6px; padding:6px 10px !important; margin-bottom:4px; }
div[data-testid="stMetricLabel"] p { font-size:0.7rem !important; font-weight:600 !important; color:#2b474b !important; text-transform:uppercase; letter-spacing:0.02em; }
div[data-testid="stMetricValue"] { font-size:1.1rem !important; font-weight:700 !important; color:#082326 !important; }

div[data-testid="stExpander"], div[data-testid="stPlotlyChart"] { background:#ffffff; border:1px solid #cfd9db; border-radius:6px; padding:2px; }
.stButton>button, .stDownloadButton>button { background:#0f766e; border:1px solid #0b5d56; border-radius:5px; padding:0.25rem 0.7rem !important; min-height:1.95rem !important; }
.stApp .stButton>button p, .stApp .stDownloadButton>button p { color:#ffffff !important; font-weight:600 !important; font-size:0.92rem !important; }
.stButton>button:disabled { background:#9eb4b1; border-color:#8fa6a3; }

.hero, .callout { background:#ffffff; border:1px solid #cfd9db; border-radius:6px; padding:7px 11px; margin:3px 0 6px; font-size:0.8rem; color:#0b1f22; }
.callout { display:flex; gap:10px; border-left:4px solid #0f766e; }
.callout.warn { border-left-color:#c88200; background:#fffcf2; }
.callout.danger { border-left-color:#b42318; background:#fef4f2; }
.callout.ok { border-left-color:#0f766e; background:#f2fbf9; }
.c-title { font-weight:700; color:#082326; font-size:0.81rem; }
.c-body { color:#173135; font-size:0.79rem; }
.c-ico { font-weight:800; color:#0f766e; }

.tbl-wrap { max-height:320px; overflow:auto; background:#ffffff; border:1px solid #cfd9db; border-radius:6px; margin:3px 0 7px; }
.tbl-wrap table { width:100%; border-collapse:collapse; color:#0b1f22; font-size:0.88rem; }
.tbl-wrap th { position:sticky; top:0; background:#082326; color:#ffffff; text-align:left; padding:5px 8px; white-space:nowrap; font-weight:600; }
.tbl-wrap td { padding:4px 8px; border-bottom:1px solid #e6edef; color:#0b1f22; }
.tbl-wrap tr:nth-child(even) td { background:#f8fafb; }

.bdg { padding:1px 7px; border-radius:4px; font-weight:700; font-size:0.7rem; background:#e2e8ea; color:#082326; }
.b-High, .b-Pressure { background:#fbd5ca; color:#7a1c12; }
.b-Medium { background:#fae7ad; color:#5c3d00; }
.b-Low, .b-Relief { background:#cdebe3; color:#064e4b; }

.sum { background:#ffffff; border:1px solid #cfd9db; border-left:4px solid #0f766e; border-radius:6px; padding:7px 12px; margin:3px 0 7px; color:#0b1f22; font-size:0.79rem; }
.sum ul { margin:3px 0 0 16px; padding:0; } .sum li { margin:2px 0; color:#0b1f22; }
/* Circular file upload controls. The native Streamlit uploader remains functional/accessibile. */
div[data-testid="stFileUploader"] { width:100%; display:flex; justify-content:center; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
  box-sizing:border-box; width:120px !important; min-width:120px !important;
  height:120px !important; min-height:120px !important; padding:8px !important;
  border:2px dashed #98a2b3 !important; border-radius:50% !important;
  background:#f9fafb !important; display:flex; align-items:center; justify-content:center;
  text-align:center; overflow:hidden;
}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] > div {
  flex-direction:column !important; gap:3px !important; align-items:center !important;
}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] small,
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] div:first-child {
  display:none !important;
}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button {
  min-height:28px !important; padding:2px 7px !important; font-size:11px !important;
}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] svg {
  width:25px !important; height:25px !important; color:#475467 !important;
}
.upload-field-title { text-align:center; min-height:42px; font-weight:700; font-size:0.88rem; color:#173135; }
.upload-fields { font-size:0.82rem; line-height:1.5; color:#475467; text-align:left; }
.roman-summary { background:#fff; border:1px solid #cfd9db; border-left:4px solid #0f766e;
  border-radius:6px; padding:16px 18px; margin:8px 0 14px; font-size:1rem; line-height:1.8; color:#173135; }



/* ==================================================================
   CASHFLOW AI — ORIGINAL WORKSPACE UI (presentation layer only)
   Inspired by modern spreadsheet/analytics SaaS conventions; no copied
   SheetWise assets, branding, text, or proprietary layout.
   ================================================================== */
:root {
  --cf-bg:#f5f7fb; --cf-surface:#ffffff; --cf-ink:#182230;
  --cf-muted:#667085; --cf-line:#e4e9f0; --cf-primary:#3157d5;
  --cf-primary-soft:#edf2ff; --cf-teal:#0f8b83; --cf-shadow:0 5px 20px rgba(16,24,40,.055);
}
.stApp { background:var(--cf-bg) !important; }
.block-container { padding:1.15rem 2rem 2rem !important; max-width:1600px !important; }
header[data-testid="stHeader"] { background:rgba(245,247,251,.88) !important; }
#MainMenu { visibility:hidden; }
footer { visibility:hidden; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button,
.stApp textarea, .stApp select { font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif !important; }
.stApp h1 { color:#172033 !important; font-size:1.8rem !important; letter-spacing:-.045em !important; }
.stApp h2 { color:#172033 !important; font-size:1.38rem !important; letter-spacing:-.025em !important; margin-top:.7rem !important; }
.stApp h3 { color:#25324a !important; font-size:1.08rem !important; letter-spacing:-.015em !important; }
.stApp p, .stApp li, .stApp label { color:#475467 !important; }
.stCaption, [data-testid="stCaptionContainer"] p { color:#7b8495 !important; font-size:.82rem !important; }

/* Branded workspace header */
.cf-brandbar { background:linear-gradient(110deg,#fff 0%,#fbfcff 70%,#f1f5ff 100%) !important;
  border:1px solid #e4e9f2 !important; border-left:4px solid #3157d5 !important;
  border-radius:16px !important; padding:13px 18px !important; margin:0 0 15px !important;
  box-shadow:var(--cf-shadow) !important; }
.cf-logo-box { width:44px !important; height:44px !important; }
.cf-wordmark { font-family:Inter,system-ui,sans-serif !important; font-size:1.45rem !important;
  font-weight:800 !important; letter-spacing:-.055em !important; }
.cf-wm-dark { color:#172033 !important; }
.cf-wm-teal { color:#3157d5 !important; }
.cf-tagline { color:#667085 !important; font-size:.82rem !important; font-weight:500 !important; }
.cf-badge { color:#3157d5 !important; background:#edf2ff !important; border:1px solid #dce5ff !important;
  border-radius:999px !important; padding:6px 11px !important; font-size:.66rem !important; }

/* Sidebar: distinct workspace rail */
section[data-testid="stSidebar"] { background:#17233c !important; min-width:258px !important; max-width:258px !important;
  border-right:1px solid #243452 !important; }
section[data-testid="stSidebar"] > div { display:none !important; }
section[data-testid="stSidebar"] :is(h1,h2,h3,label,p,span,small,div) { color:#e8eefb !important; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#b9c5dc !important; font-size:.77rem !important; font-weight:600 !important; }
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background:#fff !important; color:#172033 !important; border:1px solid #d9e0ec !important; border-radius:9px !important; }
section[data-testid="stSidebar"] hr { border-color:#344361 !important; margin:1rem 0 !important; }
section[data-testid="stSidebar"] .stButton button, section[data-testid="stSidebar"] .stDownloadButton button {
  background:#3157d5 !important; border:1px solid #4268e4 !important; border-radius:9px !important;
  min-height:2.45rem !important; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong { color:#fff !important; }

/* Navigation tabs become a modern app navigation strip */
div[data-testid="stTabs"] { margin-top:4px !important; }
div[data-baseweb="tab-list"] { gap:5px !important; padding:6px !important; margin:0 0 17px !important;
  background:#fff !important; border:1px solid #e5eaf2 !important; border-radius:13px !important;
  box-shadow:0 2px 8px rgba(16,24,40,.035) !important; overflow-x:auto !important; }
button[data-baseweb="tab"] { border-radius:9px !important; padding:9px 14px !important; min-height:39px !important;
  background:transparent !important; border:0 !important; }
button[data-baseweb="tab"] p { color:#667085 !important; font-size:.82rem !important; font-weight:650 !important; white-space:nowrap !important; }
button[data-baseweb="tab"][aria-selected="true"] { background:#edf2ff !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color:#3157d5 !important; font-weight:750 !important; }
div[data-baseweb="tab-highlight"] { display:none !important; }

/* KPI cards */
div[data-testid="stMetric"] { background:#fff !important; border:1px solid #e6eaf1 !important;
  border-radius:14px !important; padding:15px 16px !important; min-height:102px !important;
  box-shadow:var(--cf-shadow) !important; transition:transform .15s ease,box-shadow .15s ease !important; }
div[data-testid="stMetric"]:hover { transform:translateY(-2px); box-shadow:0 9px 24px rgba(16,24,40,.09) !important; }
div[data-testid="stMetricLabel"] p { color:#778196 !important; font-size:.72rem !important; font-weight:700 !important;
  letter-spacing:.045em !important; text-transform:uppercase !important; }
div[data-testid="stMetricValue"] { color:#172033 !important; font-size:1.55rem !important; font-weight:800 !important; letter-spacing:-.04em !important; }
div[data-testid="stMetricDelta"] { font-size:.76rem !important; }

/* Charts, tables, expanders and alerts */
div[data-testid="stPlotlyChart"], div[data-testid="stExpander"],
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
  background:#fff !important; border:1px solid #e6eaf1 !important; border-radius:14px !important;
  box-shadow:0 3px 12px rgba(16,24,40,.035) !important; overflow:hidden !important; }
div[data-testid="stExpander"] summary { color:#25324a !important; font-weight:650 !important; }
div[data-testid="stAlert"] { border-radius:12px !important; border:1px solid #e6eaf1 !important; }
.stButton>button, .stDownloadButton>button, [data-testid="stLinkButton"] a {
  background:#3157d5 !important; color:#fff !important; border:1px solid #3157d5 !important;
  border-radius:9px !important; padding:.48rem .95rem !important; min-height:2.45rem !important;
  font-weight:650 !important; box-shadow:0 2px 5px rgba(49,87,213,.12) !important; }
.stButton>button:hover, .stDownloadButton>button:hover { background:#2648b8 !important; border-color:#2648b8 !important; }
.stButton>button:disabled { background:#c7d0e4 !important; border-color:#c7d0e4 !important; }
[data-baseweb="input"] input, [data-baseweb="select"] > div, [data-testid="stDateInput"] input,
.stTextArea textarea { border-radius:9px !important; border-color:#dce2ec !important; }

/* Upload panel: rectangular drop areas like a modern data workspace */
div[data-testid="stFileUploader"] { width:100%; display:flex; justify-content:center; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
  box-sizing:border-box; width:100% !important; min-width:0 !important; height:108px !important;
  min-height:108px !important; padding:9px !important; border:1.5px dashed #b8c5dc !important;
  border-radius:13px !important; background:#fbfcff !important; display:flex; align-items:center;
  justify-content:center; text-align:center; overflow:hidden; transition:all .15s ease !important; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]:hover {
  border-color:#3157d5 !important; background:#f3f6ff !important; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] > div {
  flex-direction:column !important; gap:3px !important; align-items:center !important; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] small { display:none !important; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button {
  min-height:27px !important; padding:2px 8px !important; font-size:11px !important; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] svg {
  width:23px !important; height:23px !important; color:#3157d5 !important; }
.upload-field-title { color:#26344d !important; font-size:.84rem !important; font-weight:750 !important; min-height:38px !important; }
.upload-fields { color:#7a8497 !important; font-size:.7rem !important; line-height:1.45 !important; }

/* Custom summary and callouts */
.roman-summary { background:linear-gradient(115deg,#fff 0%,#f8faff 100%) !important;
  border:1px solid #e1e8f6 !important; border-left:4px solid #3157d5 !important;
  border-radius:14px !important; padding:18px 20px !important; margin:10px 0 17px !important;
  color:#344054 !important; font-size:.96rem !important; line-height:1.85 !important;
  box-shadow:0 3px 12px rgba(16,24,40,.035) !important; }
.hero, .callout { background:#fff !important; border:1px solid #e6eaf1 !important;
  border-radius:12px !important; padding:13px 15px !important; margin:8px 0 12px !important; }
.callout { border-left:4px solid #3157d5 !important; }
.callout.warn { border-left-color:#d69b25 !important; background:#fffdf7 !important; }
.callout.danger { border-left-color:#d04444 !important; background:#fff8f7 !important; }
.callout.ok { border-left-color:#16856f !important; background:#f7fcfa !important; }
.sum { border:1px solid #e4e9f2 !important; border-left:4px solid #3157d5 !important;
  border-radius:12px !important; padding:14px 16px !important; }
.tbl-wrap { border:1px solid #e4e9f2 !important; border-radius:12px !important; }
.tbl-wrap th { background:#f1f4fa !important; color:#344054 !important; padding:10px 12px !important; }
.tbl-wrap td { padding:9px 12px !important; }

.cf-workspace-context { display:flex; align-items:center; justify-content:space-between; gap:12px;
  padding:4px 3px 13px; margin:0 0 4px; }
.cf-workspace-context > div { display:flex; flex-direction:column; gap:2px; }
.cf-context-kicker { color:#8a94a6; font-size:.63rem; font-weight:800; letter-spacing:.13em; }
.cf-workspace-context strong { color:#202b40; font-size:1.08rem; letter-spacing:-.025em; }
.cf-context-sub { color:#7a8497; font-size:.78rem; }
.cf-context-chip { color:#3157d5; background:#edf2ff; border:1px solid #dce5ff; border-radius:999px;
  padding:6px 10px; font-size:.64rem; font-weight:800; letter-spacing:.045em; white-space:nowrap; }
/* Responsive layout */
@media (max-width:900px) {
  .block-container { padding:.8rem .75rem 1.4rem !important; }
  .cf-tagline { display:none !important; }
  .cf-badge { font-size:.56rem !important; }
  section[data-testid="stSidebar"] { min-width:220px !important; max-width:220px !important; }
  button[data-baseweb="tab"] { padding:8px 10px !important; }
}


/* CASHFLOW FINANCIAL SERVICES DESIGN SYSTEM - global shell */
:root { --cf-navy:#101d37; --cf-blue:#315fd0; --cf-canvas:#f3f6fb; --cf-border:#e2e8f2; --cf-text:#1c2942; --cf-muted:#75829a; }
html, body, [class*="css"] { font-family:Inter,Segoe UI,system-ui,sans-serif !important; }
.stApp { background:var(--cf-canvas) !important; color:var(--cf-text) !important; }
.block-container { max-width:1600px !important; padding:1.15rem 1.5rem 2.5rem !important; }
header[data-testid="stHeader"] { background:transparent !important; }
#MainMenu, footer { visibility:hidden !important; }
section[data-testid="stSidebar"] { display:none !important; width:0 !important; }
section[data-testid="stSidebar"] > div { display:none !important; }
section[data-testid="stSidebar"] :is(h1,h2,h3,p,label,span,small,div) { display:none !important; }


.cf-brandbar { background:#fff !important; border:1px solid var(--cf-border) !important; border-left:4px solid var(--cf-blue) !important; border-radius:14px !important; padding:12px 16px !important; box-shadow:0 3px 12px rgba(20,36,66,.04) !important; }
.cf-wordmark { color:#152746 !important; }
.cf-tagline { color:#75829a !important; }
.cf-badge { background:#edf2ff !important; color:#315fd0 !important; border-color:#dbe5ff !important; border-radius:999px !important; }
.cf-workspace-context { background:#fff !important; border:1px solid var(--cf-border) !important; border-radius:13px !important; padding:14px 17px !important; margin:12px 0 15px !important; box-shadow:0 3px 12px rgba(20,36,66,.035) !important; }
.cf-context-kicker { color:#8793a8 !important; }
.cf-workspace-context strong { color:#1c2942 !important; }
.cf-context-sub { color:#75829a !important; }
.cf-context-chip { background:#edf2ff !important; border-color:#dbe5ff !important; color:#315fd0 !important; }
.stApp h1,.stApp h2,.stApp h3 { color:#1c2942 !important; letter-spacing:-.025em !important; }
.stApp h1 { font-size:1.65rem !important; font-weight:800 !important; }
.stApp h2 { font-size:1.25rem !important; font-weight:800 !important; }
.stApp h3 { font-size:1.02rem !important; font-weight:750 !important; }
.stApp p,.stApp li,.stApp label,.stCaption { color:#53627b !important; }
/* Navigation tabs become a Power BI-like report ribbon. */
div[data-baseweb="tab-list"] { display:flex !important; gap:5px !important; padding:6px !important; margin:12px 0 16px !important; background:#e9eef7 !important; border:1px solid #dfe6f1 !important; border-radius:12px !important; overflow-x:auto !important; }
button[data-baseweb="tab"] { border-radius:8px !important; padding:9px 14px !important; background:transparent !important; border:1px solid transparent !important; }
button[data-baseweb="tab"] p { color:#66748c !important; font-size:.82rem !important; font-weight:750 !important; white-space:nowrap !important; }
button[data-baseweb="tab"][aria-selected="true"] { background:#fff !important; border-color:#dce4f1 !important; box-shadow:0 2px 7px rgba(20,36,66,.07) !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color:#315fd0 !important; }
div[data-baseweb="tab-highlight"] { background:#315fd0 !important; height:0 !important; }
/* KPI, chart and table surfaces across all report pages. */
div[data-testid="stMetric"] { background:#fff !important; border:1px solid var(--cf-border) !important; border-top:3px solid #315fd0 !important; border-radius:12px !important; padding:13px 15px !important; box-shadow:0 3px 12px rgba(20,36,66,.04) !important; }
div[data-testid="stMetricLabel"] p { color:#75829a !important; font-size:.69rem !important; font-weight:800 !important; letter-spacing:.07em !important; }
div[data-testid="stMetricValue"] { color:#1c2942 !important; font-size:1.35rem !important; font-weight:800 !important; }
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"], div[data-testid="stTable"], div[data-testid="stExpander"] { background:#fff !important; border:1px solid var(--cf-border) !important; border-radius:12px !important; box-shadow:0 3px 12px rgba(20,36,66,.035) !important; overflow:hidden !important; }
div[data-testid="stExpander"] summary { color:#263550 !important; font-weight:750 !important; }
div[data-testid="stAlert"] { border-radius:11px !important; border:1px solid var(--cf-border) !important; }
.stButton>button,.stDownloadButton>button,[data-testid="stLinkButton"] a { background:#315fd0 !important; color:#fff !important; border:1px solid #315fd0 !important; border-radius:9px !important; min-height:2.45rem !important; padding:.48rem .95rem !important; font-weight:750 !important; box-shadow:0 2px 6px rgba(49,95,208,.15) !important; }
.stButton>button:hover,.stDownloadButton>button:hover { background:#244cae !important; border-color:#244cae !important; }
[data-baseweb="input"] input,[data-baseweb="select"]>div,[data-testid="stDateInput"] input,.stTextArea textarea { border-radius:9px !important; border-color:#dce3ef !important; }
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] { border:1.5px dashed #b7c5df !important; border-radius:12px !important; background:#fbfcff !important; }
.roman-summary { background:linear-gradient(115deg,#fff,#f7f9ff) !important; border:1px solid #dfe7f5 !important; border-left:4px solid #315fd0 !important; border-radius:13px !important; padding:16px 19px !important; color:#34435c !important; line-height:1.85 !important; box-shadow:0 3px 12px rgba(20,36,66,.035) !important; }
.tbl-wrap { border:1px solid var(--cf-border) !important; border-radius:12px !important; overflow:auto !important; }
.tbl-wrap th { background:#edf2fa !important; color:#34435c !important; }
@media(max-width:900px){ .block-container{padding:.8rem .7rem 1.5rem !important;} section[data-testid="stSidebar"]{display:none !important;width:0!important;} div[data-baseweb="tab-list"]{gap:2px !important;} button[data-baseweb="tab"]{padding:7px 9px !important;} }

/* MUSEMIND-INSPIRED FINTECH EXPERIENCE: elevated surfaces, depth and calm contrast. */
:root{--cf-blue:#3157d5;--cf-blue-deep:#193c9a;--cf-cyan:#16979b;--cf-ink:#15233d;--cf-muted:#75839b;--cf-line:#e4eaf4;}
.stApp{background:radial-gradient(ellipse at 8% 0%,rgba(49,87,213,.10),transparent 31%),radial-gradient(ellipse at 95% 12%,rgba(22,151,155,.08),transparent 27%),linear-gradient(145deg,#f7f9fd 0%,#eef3fa 100%)!important;}
.block-container{max-width:1680px!important;padding:1.1rem 1.45rem 3rem!important;}
.cf-brandbar{border:1px solid rgba(255,255,255,.9)!important;border-radius:18px!important;padding:13px 18px!important;box-shadow:0 12px 30px rgba(24,44,83,.075),0 2px 5px rgba(24,44,83,.035)!important;backdrop-filter:blur(16px)!important;}
.cf-workspace-context{position:relative;overflow:hidden;border:1px solid #dce5f4!important;border-radius:20px!important;padding:24px 26px!important;margin:16px 0 18px!important;background:linear-gradient(112deg,#fff 0%,#f3f7ff 58%,#eefbfa 100%)!important;box-shadow:0 18px 35px rgba(28,52,98,.09),0 4px 10px rgba(28,52,98,.04),inset 0 1px 0 #fff!important;}
.cf-workspace-context:after{content:"";position:absolute;width:260px;height:260px;right:-80px;top:-145px;border-radius:50%;background:radial-gradient(circle,rgba(49,87,213,.16),rgba(49,87,213,0) 68%);pointer-events:none;}
.cf-workspace-context strong{display:block!important;font-size:1.65rem!important;font-weight:850!important;letter-spacing:-.055em!important;margin:5px 0!important;}
.cf-context-kicker{font-size:.67rem!important;font-weight:850!important;letter-spacing:.16em!important;color:#3157d5!important;}
.cf-context-sub{display:block!important;font-size:.9rem!important;margin-top:3px!important;}
.cf-context-chip{position:relative;z-index:1;padding:8px 13px!important;border-radius:999px!important;font-size:.65rem!important;box-shadow:0 4px 10px rgba(49,87,213,.08)!important;}
/* Always-open workspace settings: a raised 3D panel, not a popover/button. */
div[data-testid="stVerticalBlockBorderWrapper"]{border:1px solid rgba(215,225,241,.95)!important;border-radius:19px!important;background:linear-gradient(145deg,rgba(255,255,255,.98),rgba(246,249,255,.96))!important;box-shadow:0 16px 30px rgba(24,44,83,.075),0 5px 10px rgba(24,44,83,.035),inset 0 1px 0 #fff!important;padding:7px!important;}
.cf-panel-kicker{font-size:.66rem;font-weight:850;letter-spacing:.15em;color:#3157d5;margin:2px 0 10px 2px;}
/* The report workspace is open and visually framed like a floating product surface. */
div[data-testid="stTabs"]{margin-top:18px!important;padding:13px!important;border:1px solid rgba(214,225,242,.98)!important;border-radius:22px!important;background:linear-gradient(145deg,rgba(255,255,255,.98),rgba(247,249,254,.98))!important;box-shadow:0 24px 48px rgba(26,45,82,.11),0 8px 18px rgba(26,45,82,.055),inset 0 1px 0 #fff!important;}
div[data-baseweb="tab-list"]{background:linear-gradient(90deg,#edf2fb,#f5f8fd)!important;border:1px solid #e1e8f4!important;border-radius:14px!important;padding:7px!important;gap:6px!important;}
button[data-baseweb="tab"]{border-radius:10px!important;padding:10px 15px!important;transition:all .18s ease!important;}
button[data-baseweb="tab"]:hover{background:#fff!important;transform:translateY(-1px)!important;box-shadow:0 5px 12px rgba(32,55,100,.07)!important;}
button[data-baseweb="tab"][aria-selected="true"]{background:linear-gradient(135deg,#fff,#f2f6ff)!important;border:1px solid #dce6fb!important;box-shadow:0 5px 14px rgba(49,87,213,.12),inset 0 1px 0 #fff!important;}
button[data-baseweb="tab"][aria-selected="true"] p{color:#244fc2!important;}
/* Soft, dimensional KPI cards and chart surfaces. */
div[data-testid="stMetric"]{position:relative;border:1px solid #e4eaf4!important;border-radius:16px!important;background:linear-gradient(145deg,#fff,#f9fbff)!important;padding:17px 18px!important;box-shadow:0 10px 22px rgba(25,46,87,.055),0 2px 5px rgba(25,46,87,.025),inset 0 1px 0 #fff!important;transition:transform .18s ease,box-shadow .18s ease!important;}
div[data-testid="stMetric"]:hover{transform:translateY(-3px)!important;box-shadow:0 17px 28px rgba(25,46,87,.09)!important;}
div[data-testid="stMetricValue"]{font-size:1.55rem!important;letter-spacing:-.045em!important;}
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"],div[data-testid="stTable"],div[data-testid="stExpander"]{border:1px solid #e3eaf5!important;border-radius:16px!important;box-shadow:0 9px 22px rgba(25,46,87,.045),inset 0 1px 0 #fff!important;}
div[data-testid="stExpander"] summary{padding:9px 12px!important;}
.stButton>button,.stDownloadButton>button,[data-testid="stLinkButton"] a{border-radius:11px!important;min-height:2.65rem!important;background:linear-gradient(135deg,#315fd0,#2449b4)!important;box-shadow:0 7px 14px rgba(49,95,208,.18)!important;transition:all .18s ease!important;}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 11px 20px rgba(49,95,208,.23)!important;}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #aebfe0!important;border-radius:15px!important;background:linear-gradient(145deg,#fff,#f6f9ff)!important;box-shadow:inset 0 1px 0 #fff!important;}
[data-testid="stPopover"] button{border-radius:999px!important;}
@media(max-width:900px){.block-container{padding:.75rem .65rem 1.5rem!important;}div[data-testid="stTabs"]{padding:7px!important;border-radius:15px!important;}div[data-baseweb="tab-list"]{overflow-x:auto!important;}button[data-baseweb="tab"]{padding:8px 10px!important;} .cf-workspace-context{padding:18px!important;}}


/* FINANCE PRO DESIGN SYSTEM — clear typography, restrained colour, precise spacing */
:root{
 --fp-bg:#eef2f6;--fp-surface:#ffffff;--fp-surface-2:#f7f9fc;
 --fp-ink:#142238;--fp-muted:#53647a;--fp-line:#d7e0ea;
 --fp-navy:#10243b;--fp-teal:#087f72;--fp-blue:#2457c5;
}
html,body,[class*="css"],.stApp{font-family:'Inter','Segoe UI',sans-serif!important;font-size:16px!important;}
.stApp{background:linear-gradient(135deg,#edf2f7 0%,#f7f9fc 54%,#e9f1f5 100%)!important;color:var(--fp-ink)!important;}
.block-container{max-width:1600px!important;padding:1.35rem 1.55rem 2.2rem!important;}
.stApp h1{font-size:2rem!important;line-height:1.2!important;font-weight:800!important;letter-spacing:-.045em!important;color:var(--fp-navy)!important;}
.stApp h2{font-size:1.55rem!important;line-height:1.3!important;font-weight:750!important;color:var(--fp-navy)!important;}
.stApp h3{font-size:1.22rem!important;font-weight:750!important;color:var(--fp-navy)!important;}
.stApp p,.stApp li,.stApp label,.stCaption,.stMarkdown,.stText,.stRadio label,.stCheckbox label{
 color:#26384e!important;font-size:1rem!important;line-height:1.58!important;
}
.stCaption,small{color:#53647a!important;}
.cf-brandbar{background:#fff!important;border:1px solid #dce4ed!important;border-left:5px solid #087f72!important;border-radius:16px!important;padding:14px 20px!important;box-shadow:0 8px 24px rgba(20,39,66,.06)!important;}
.cf-wordmark{font-family:'Manrope','Inter',sans-serif!important;font-size:1.75rem!important;letter-spacing:-.05em!important;}
.cf-tagline{font-size:.94rem!important;color:#53647a!important;}
.cf-badge{background:#e8f5f2!important;color:#086b61!important;border-color:#b8ded6!important;font-size:.72rem!important;}
.cf-workspace-context{background:linear-gradient(115deg,#fff 0%,#f6f9ff 62%,#edf7f7 100%)!important;border:1px solid #dce5ef!important;border-radius:20px!important;padding:27px 30px!important;box-shadow:0 14px 32px rgba(24,43,70,.08)!important;}
.cf-workspace-context strong{font-size:2rem!important;color:#142238!important;}
.cf-context-kicker,.cf-panel-kicker{color:#2457c5!important;font-size:.74rem!important;letter-spacing:.16em!important;}
.cf-context-sub{font-size:1rem!important;color:#53647a!important;}
.cf-context-chip{background:#edf3ff!important;color:#2457c5!important;border:1px solid #d5e1fa!important;font-size:.72rem!important;}
div[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(145deg,#fff,#f7f9fc)!important;border:1px solid #dce4ed!important;border-radius:18px!important;box-shadow:0 12px 28px rgba(20,39,66,.07),inset 0 1px 0 #fff!important;padding:12px!important;}
div[data-testid="stTabs"]{background:#fff!important;border:1px solid #dce4ed!important;border-radius:18px!important;box-shadow:0 14px 34px rgba(20,39,66,.075)!important;padding:16px!important;}
div[data-baseweb="tab-list"]{background:#f1f5f9!important;border:1px solid #e0e7ef!important;border-radius:13px!important;padding:6px!important;gap:5px!important;}
button[data-baseweb="tab"]{padding:11px 14px!important;border-radius:9px!important;}
button[data-baseweb="tab"] p{font-size:.94rem!important;font-weight:650!important;color:#465a72!important;}
button[data-baseweb="tab"][aria-selected="true"]{background:#fff!important;border:1px solid #d7e2ef!important;box-shadow:0 3px 10px rgba(20,39,66,.08)!important;}
button[data-baseweb="tab"][aria-selected="true"] p{color:#174c9c!important;}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#f8fbff)!important;border:1px solid #dce5ef!important;border-radius:15px!important;padding:18px!important;box-shadow:0 8px 20px rgba(20,39,66,.055)!important;}
div[data-testid="stMetricLabel"] p{font-size:.78rem!important;font-weight:750!important;color:#53647a!important;letter-spacing:.055em!important;}
div[data-testid="stMetricValue"]{font-size:1.75rem!important;font-weight:800!important;color:#142238!important;}
.stButton>button,.stDownloadButton>button,[data-testid="stLinkButton"] a{background:linear-gradient(135deg,#087f72,#096b64)!important;border:1px solid #086b61!important;border-radius:10px!important;min-height:2.8rem!important;font-weight:700!important;box-shadow:0 5px 13px rgba(8,127,114,.16)!important;}
.stButton>button p,.stDownloadButton>button p{color:#fff!important;font-size:.96rem!important;font-weight:700!important;}
[data-baseweb="input"] input,[data-baseweb="select"]>div,.stTextArea textarea,
[data-testid="stDateInput"] input,[data-testid="stNumberInput"] input{
 background:#fff!important;color:#142238!important;border-color:#cbd6e2!important;
 font-size:1rem!important;font-weight:550!important;min-height:2.8rem!important;
}
[data-baseweb="input"] input::placeholder,.stTextArea textarea::placeholder{color:#718198!important;opacity:1!important;}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]{
 width:100%!important;min-width:0!important;height:126px!important;min-height:126px!important;
 border:1.5px dashed #9aacc2!important;border-radius:14px!important;background:#f8fafd!important;
}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"]{display:block!important;color:#53647a!important;font-size:.82rem!important;}
[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button{
 background:#eaf1fb!important;color:#174c9c!important;border:1px solid #d0def1!important;
 border-radius:8px!important;font-size:.85rem!important;
}
.upload-field-title{font-size:1rem!important;color:#142238!important;min-height:34px!important;}
.upload-fields{font-size:.88rem!important;color:#53647a!important;}
div[data-testid="stDataFrame"],div[data-testid="stTable"],div[data-testid="stPlotlyChart"],
div[data-testid="stExpander"]{background:#fff!important;border:1px solid #dce4ed!important;border-radius:14px!important;}
[data-testid="stPopover"] button{color:#174c9c!important;background:#eef3fb!important;border:1px solid #d7e2ef!important;}
input[type="checkbox"]{accent-color:#087f72!important;}
@media(max-width:900px){
 .block-container{padding:.8rem .65rem 1.4rem!important;}
 .cf-workspace-context{padding:19px!important;}
 .cf-workspace-context strong{font-size:1.55rem!important;}
 div[data-testid="stTabs"]{padding:8px!important;}
 div[data-baseweb="tab-list"]{overflow-x:auto!important;}
}

</style>
""", unsafe_allow_html=True)

for k, v in {"biz_name": "My Distributor", "currency": "PKR", "opening_cash": 0.0, "min_cash": 0.0,
             "asof": date.today(), "include_new": True, "synthetic": False, "sample": None,
             "chat": [], "insights": "", "confirmed": False, "known_df": empty_known(), "dark_mode": False}.items():
    st.session_state.setdefault(k, v)

render_brand_header()
st.markdown(
    """<div class="cf-workspace-context"><div><span class="cf-context-kicker">CASHFLOW AI / EXECUTIVE WORKSPACE</span><strong>Finance Control Centre</strong><span class="cf-context-sub">A clear view of cash, collections and upcoming commitments</span></div><span class="cf-context-chip">●&nbsp; FINANCIAL CONTROL</span></div>""",
    unsafe_allow_html=True,
)
# Workspace is deliberately OPEN on the page inside a raised, glass-like panel.
with st.container(border=True):
    st.markdown('<div class="cf-panel-kicker">WORKSPACE CONFIGURATION</div>', unsafe_allow_html=True)
    ctrl_a, ctrl_b, ctrl_c, ctrl_d = st.columns([1.15, 1.0, 1.15, 1.0])
    with ctrl_a:
        st.text_input("Business name", key="biz_name")
    with ctrl_b:
        st.text_input("Currency", key="currency")
    with ctrl_c:
        st.number_input("Opening cash balance", key="opening_cash", step=100000.0, format="%.0f")
    with ctrl_d:
        st.number_input("Minimum cash threshold", key="min_cash", min_value=0.0, step=100000.0, format="%.0f")
    set_a, set_b, set_c, set_d = st.columns([1.15, 1.0, 1.0, 1.0])
    with set_a:
        st.date_input("As-of date", key="asof", help="Opening cash is the balance on this date.")
    with set_b:
        st.session_state["dark_mode"] = st.toggle("Dark theme", value=st.session_state.get("dark_mode", False), key="theme_toggle")
    with set_c:
        st.button("Load demo data", on_click=load_sample, use_container_width=True)
    with set_d:
        st.button("Clear demo data", on_click=clear_sample, use_container_width=True)
    st.caption("Single-user MVP. " + DISCLAIMER)

# Apply the selected theme to the complete application shell and Plotly template.
if not st.session_state["dark_mode"]:
    pio.templates.default = "cf"
if st.session_state["dark_mode"]:
    pio.templates["cf_dark"] = go.layout.Template(layout=go.Layout(
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#e7edf7", size=11),
        paper_bgcolor="#111c2e", plot_bgcolor="#111c2e",
        xaxis=dict(gridcolor="#26344d", linecolor="#8291aa", tickfont=dict(color="#c4d0e2")),
        yaxis=dict(gridcolor="#26344d", linecolor="#8291aa", tickfont=dict(color="#c4d0e2")),
        colorway=["#65b8ff", "#f2b84b", "#7dd3b0", "#f18b8b", "#a99cff"]))
    pio.templates.default = "cf_dark"
    st.markdown("""<style>
    :root{--cf-canvas:#0b1220;--cf-border:#26344d;--cf-text:#e7edf7;--cf-muted:#a8b5ca;}
    .stApp{background:#0b1220!important;color:#e7edf7!important;}
    .stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stCaption{color:#e7edf7!important;}
    div[data-testid="stMetric"],div[data-testid="stExpander"],div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"],div[data-testid="stTable"]{background:#111c2e!important;border-color:#26344d!important;}
    div[data-testid="stMetricValue"],div[data-testid="stMetricLabel"] p{color:#e7edf7!important;}
    .cf-brandbar,.cf-workspace-context,.hero,.callout,.roman-summary{background:#111c2e!important;color:#e7edf7!important;border-color:#26344d!important;}
    div[data-testid="stVerticalBlockBorderWrapper"],div[data-testid="stTabs"]{background:linear-gradient(145deg,#111c2e,#0e192a)!important;border-color:#26344d!important;box-shadow:0 20px 42px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.04)!important;}
    div[data-baseweb="tab-list"]{background:#17243a!important;border-color:#26344d!important;}
    button[data-baseweb="tab"][aria-selected="true"]{background:#223451!important;border-color:#314969!important;}
    .cf-panel-kicker{color:#83a7ff!important;}
    .cf-workspace-context strong,.cf-context-sub,.c-title,.c-body{color:#e7edf7!important;}
    div[data-baseweb="tab-list"]{background:#17243a!important;border-color:#26344d!important;}
    button[data-baseweb="tab"][aria-selected="true"]{background:#243654!important;}
    button[data-baseweb="tab"] p{color:#c4d0e2!important;}
    [data-baseweb="input"] input,[data-baseweb="select"]>div,.stTextArea textarea{background:#111c2e!important;color:#e7edf7!important;}
    div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]{background:#111c2e!important;border-color:#496184!important;}
    
/* DARK FINANCE PRO — enforce readable contrast on every widget and text surface */
:root{
 --fp-bg:#0b1422;--fp-surface:#142237;--fp-surface-2:#192b42;
 --fp-ink:#f3f7fc;--fp-muted:#c2cede;--fp-line:#34465f;
}
html,body,[class*="css"],.stApp{color:#f3f7fc!important;}
.stApp{background:linear-gradient(135deg,#0a1422 0%,#101e31 55%,#0b1928 100%)!important;color:#f3f7fc!important;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp strong,
.stApp p,.stApp li,.stApp label,.stApp span,.stApp small,
.stApp .stMarkdown,.stApp .stText,.stApp .stCaption,
.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p{color:#edf3fb!important;opacity:1!important;}
.stCaption,small,.cf-context-sub{color:#c2cede!important;}
.cf-brandbar,.cf-workspace-context,.hero,.callout,.roman-summary{
 background:#142237!important;color:#f3f7fc!important;border-color:#34465f!important;
}
.cf-wordmark,.cf-wm-dark,.cf-workspace-context strong{color:#f5f8fd!important;}
.cf-tagline,.cf-context-sub{color:#c2cede!important;}
.cf-badge,.cf-context-chip{background:#1d3551!important;color:#a9c9ff!important;border-color:#3b5879!important;}
.cf-context-kicker,.cf-panel-kicker{color:#9bbcff!important;}
div[data-testid="stVerticalBlockBorderWrapper"],div[data-testid="stTabs"],
div[data-testid="stMetric"],div[data-testid="stExpander"],
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"],
div[data-testid="stTable"]{
 background:linear-gradient(145deg,#172940,#122136)!important;
 border:1px solid #34465f!important;color:#edf3fb!important;
 box-shadow:0 12px 28px rgba(0,0,0,.24),inset 0 1px 0 rgba(255,255,255,.035)!important;
}
div[data-baseweb="tab-list"]{background:#1a2b42!important;border-color:#34465f!important;}
button[data-baseweb="tab"] p{color:#c7d3e3!important;opacity:1!important;font-size:.94rem!important;}
button[data-baseweb="tab"][aria-selected="true"]{background:#29415f!important;border-color:#49688d!important;}
button[data-baseweb="tab"][aria-selected="true"] p{color:#ffffff!important;}
div[data-testid="stMetricLabel"] p{color:#c2cede!important;}
div[data-testid="stMetricValue"]{color:#ffffff!important;}
.stApp [data-baseweb="input"] input,.stApp [data-baseweb="select"]>div,
.stApp [data-baseweb="select"] span,.stApp [data-baseweb="select"] input,
.stApp [data-testid="stDateInput"] input,.stApp [data-testid="stNumberInput"] input,
.stApp .stTextArea textarea,.stApp input,.stApp textarea{
 background:#0f1d30!important;color:#f7faff!important;
 -webkit-text-fill-color:#f7faff!important;border-color:#465d79!important;
 opacity:1!important;font-size:1rem!important;
}
.stApp input::placeholder,.stApp textarea::placeholder{color:#aebdd0!important;-webkit-text-fill-color:#aebdd0!important;opacity:1!important;}
.stApp [data-baseweb="select"] svg,.stApp [data-testid="stDateInput"] svg{fill:#e6edf7!important;color:#e6edf7!important;}
.stApp [role="radiogroup"] label,.stApp [role="checkbox"] label,
.stApp [data-testid="stRadio"] label,.stApp [data-testid="stCheckbox"] label{
 color:#edf3fb!important;opacity:1!important;
}
.stApp [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"]{
 background:#172940!important;border:1.5px dashed #58708f!important;color:#f3f7fc!important;
}
.stApp [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] *,
.stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"]{
 color:#e5edf8!important;opacity:1!important;
}
.stApp [data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] button{
 background:#263e5b!important;color:#fff!important;border:1px solid #58708f!important;
}
.stApp .stButton>button,.stApp .stDownloadButton>button{
 background:linear-gradient(135deg,#087f72,#08665f)!important;border-color:#2ca99b!important;
 color:#fff!important;
}
.stApp .stButton>button p,.stApp .stDownloadButton>button p{color:#fff!important;opacity:1!important;}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *,
.stApp [data-testid="stPopover"] button,.stApp [data-testid="stPopover"] button *{
 color:#edf3fb!important;opacity:1!important;
}
.stApp hr{border-color:#34465f!important;}
.tbl-wrap{background:#142237!important;border-color:#34465f!important;}
.tbl-wrap table,.tbl-wrap td{color:#edf3fb!important;}
.tbl-wrap td{border-bottom-color:#34465f!important;}
.tbl-wrap tr:nth-child(even) td{background:#192b42!important;}
.upload-field-title,.upload-fields{color:#d5dfed!important;}
.bdg{color:#142238!important;}

</style>""", unsafe_allow_html=True)

if st.session_state["synthetic"]:
    st.warning("SYNTHETIC DATA: everything shown comes from a fictional demo distributor. "
               "It is NOT real and says nothing about real-world performance.")

holder = st.container()

# ---------------------------------------------------------------- DATA (always visible above the horizontal report navigation)
data, msgs = {}, []
with holder:
    st.markdown("**Upload your financial files below. Your workspace opens automatically as soon as valid data is available.**")
    st.subheader("Upload your data")
    mode = st.radio("Data source", ["Five separate files", "One combined file (auto-normalize)", "ERP export (Tally, QuickBooks, Odoo)"], horizontal=True,
                    key="load_mode", label_visibility="collapsed")
    if mode == "Five separate files":
        raw5 = {}
        upload_columns = {
            "sales": ("Sales invoices", "invoice_id, retailer, invoice_date, due_date, amount"),
            "cust_pay": ("Customer payments", "payment_id, invoice_id, retailer, payment_date, amount"),
            "bills": ("Supplier bills", "bill_id, supplier, bill_date, due_date, amount"),
            "sup_pay": ("Supplier payments", "payment_id, bill_id, supplier, payment_date, amount"),
            "expenses": ("Operating expenses", "expense_id, category, date, amount"),
        }
        upload_cols = st.columns(5)
        for col, key in zip(upload_cols, SCHEMA):
            label, fields = upload_columns[key]
            with col:
                st.markdown(f'<div class="upload-field-title">{label}</div><div class="upload-fields">{fields}</div>', unsafe_allow_html=True)
                f = st.file_uploader("Choose file", type=["csv", "xlsx"], key=f"up_{key}", label_visibility="collapsed")
            if f is not None:
                try:
                    raw5[key] = pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
                except Exception as e:
                    msgs.append(("error", f"{label}: the file could not be read ({e})."))
        if raw5:
            canon5, iss5 = load_and_validate_data(raw5)
            msgs += iss5
            data.update(to_legacy(canon5))
    else:
        st.write("Upload ONE table that mixes everything (invoice, payment, supplier and expense columns together, or a ledger with a 'type' column). "
                 "The app detects the columns, cleans them, splits the data into the five related tables and links them with keys.")
        c1, c2 = st.columns(2)
        terms = c1.number_input("Default credit days when a due date is missing", min_value=0, max_value=365, value=30, key="flat_terms")
        dd = c2.checkbox("Collapse repeated rows caused by joins", value=True, key="flat_dedupe")
        raw = None
        if mode.startswith("ERP"):
            erp = st.selectbox("Which system did you export from?", list(ERP_PRESETS), key="erp_name")
            st.caption("Export the day book or transaction list from your ERP as CSV or Excel and upload it (several files are fine).")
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
                show(rel, dec1=["Linked %"])
                pv = st.selectbox("Preview a table", [SCHEMAS[k]["label"] for k in SCHEMAS], key="flat_prev")
                show(tables[[k for k in SCHEMAS if SCHEMAS[k]["label"] == pv][0]].head(100), money=["amount"])
            st.download_button("Download the 5 normalized files (ZIP)", tables_zip(tables), file_name="normalized_tables.zip",
                               mime="application/zip", key="dl_norm")
    msgs += cross_checks(data)
    # Routine import/cleanup messages live behind one compact control.
    # Errors stay visible so a failed upload is never hidden from the user.
    critical_msgs = [(lv, tx) for lv, tx in msgs if lv == "error"]
    routine_msgs = [(lv, tx) for lv, tx in msgs if lv != "error"]
    for level, message in critical_msgs:
        st.error(message)
    if routine_msgs:
        with st.popover(f"Processing details · {len(routine_msgs)} updates", use_container_width=False):
            st.markdown("**Import and data-quality report**")
            for level, message in routine_msgs:
                if level == "warning":
                    st.warning(message)
                elif level == "success":
                    st.success(message)
                else:
                    st.info(message)
    if not data and st.session_state["sample"] is not None:
        data = dict(st.session_state["sample"])
    for k in SCHEMAS:
        data.setdefault(k, legacy_empty(k))
    ready = len(data["sales"]) > 0 and len(data["bills"]) > 0
    if not ready:
        st.caption("The Finance Control Centre will populate automatically when valid sales invoices and supplier bills are loaded.")

# Horizontal top navigation, rendered only after the upload workspace.
tab_dash, tab_rec, tab_pay, tab_fc, tab_act, tab_mac, tab_summary, tab_rep = st.tabs(
    ["Dashboard", "Receivables", "Payables", "13-Week Forecast", "Action Plan", "Macro & News", "Roman Urdu Insights", "Reports & Export"])

if not ready:
    for t in (tab_dash, tab_rec, tab_pay, tab_fc, tab_act, tab_mac, tab_summary, tab_rep):
        with t:
            st.info("Please upload all five valid files in the Data tab to see results.")
    st.stop()

# ---------------------------------------------------------------- CALCULATE EVERYTHING ONCE
try:
    opening, threshold = float(st.session_state["opening_cash"]), float(st.session_state["min_cash"])
    cur, biz = st.session_state["currency"], st.session_state["biz_name"]
    asof = pd.Timestamp(st.session_state["asof"]).normalize()
    # Uploaded CSV/XLSX columns can arrive as pandas string/object dtypes even
    # after validation. Normalize every date and amount column again at the
    # calculation boundary so no string is ever subtracted from a float/date.
    data = enforce_legacy_types(data)
    m = prepare(data, asof)
    canon = enforce_canonical_types(to_canon(data))
    months = span_months(canon, asof)
    gated = months < MIN_MONTHS
    prio = compute_party_priorities(canon, asof)
    mc = get_macro()
    stress, cpi_u = macro_stress(mc, float(st.session_state.get("cpi_override", 0.0)))
    extra = (f"[Macro Pakistan] CPI inflation {cpi_u if cpi_u is not None else 'n/a'}%; GDP growth {mc['gdp']}%; PKR change vs prior year {mc['dep']}%; "
             f"USD/PKR {mc['usd']}; news pressure share {mc['neg_share']:.0f}%; macro stress score {stress * 100:.0f}%.\n"
             + "[Recent Pakistan headlines]\n" + "\n".join(f"{x['Source']}: {x['Headline']} ({x['Signal']})" for x in mc["news"][:12]))
    ageing = (m["inv"][m["inv"]["is_open"]].groupby("bucket", observed=False)["balance"].agg(["sum", "count"])
              .reset_index().rename(columns={"bucket": "Days overdue", "sum": "Outstanding", "count": "Invoices"}))
    res = ml = fc = dd = None
    if not gated:
        base = run_unified_engine(canon, asof, 0.0, 0.0)
        res = forecast_views(base, opening, threshold, known_arrays(st.session_state["known_df"], asof))
        ml = engine_frames(res, threshold)
        fc, dd = ml["fc"], ml["dd"]
    vis = build_visuals(res, prio, threshold)
    act = plan_actions(m, fc, None if ml is None else ml["path"], threshold, cur)
    extra += "\n" + act["text"]
    ctx = dict(act=act, m=m, fc=fc, dd=dd, ageing=ageing, opening=opening, threshold=threshold, cur=cur, biz=biz,
               synthetic=st.session_state["synthetic"], ml=ml, mc=mc, stress=stress, cpi_u=cpi_u, extra=extra)
except Exception as e:
    st.error(f"The data could not be processed: {e}")
    with st.expander("Technical details (share this if the error continues)", expanded=True):
        st.exception(e)
    st.stop()

if m["ignored"]:
    st.info(f"{m['ignored']} record(s) dated after the as-of date were ignored.")
if canon["sales"]["date"].max() < asof - pd.Timedelta(days=14):
    st.info(f"Your latest invoice is dated {canon['sales']['date'].max():%d %b %Y}. If this is not today's data, set the as-of date in Workspace settings to match.")
n_short = 0 if fc is None else int(fc["Shortage?"].sum())
low_i = 0 if fc is None else int(fc["Closing cash"].idxmin())
report_bytes = build_report(ctx)
# ---------------------------------------------------------------- DASHBOARD
with tab_dash:
    if gated:
        st.warning(GATE_MSG)
    roman_summary = build_roman_urdu_summary(cur, opening, months, gated, prio, res, threshold, m, act)
    st.markdown(f'<div class="roman-summary">{htmllib.escape(roman_summary)}</div>', unsafe_allow_html=True)
    if gated:
        for k1, k2 in (("ar_bi", "ar_bar"), ("ap_bi", "ap_bar")):
            if k1 in vis:
                a, b = st.columns([3, 2])
                a.plotly_chart(vis[k1], use_container_width=True, key="d_" + k1)
                b.plotly_chart(vis[k2], use_container_width=True, key="d_" + k2)
    else:
        components.html(dash_html(ctx), height=1580, scrolling=True)

# ---------------------------------------------------------------- RECEIVABLES
with tab_rec:
    r = m["rec"]
    st.subheader("Receivables")
    if "ar_bi" in vis:
        a_, b_ = st.columns([3, 2])
        a_.plotly_chart(vis["ar_bi"], use_container_width=True, key="r_bi")
        b_.plotly_chart(vis["ar_bar"], use_container_width=True, key="r_bar")
    c = st.columns(4)
    c[0].metric("Total outstanding", money(r["outstanding"]))
    c[1].metric("Current (not yet due)", money(r["current"]))
    c[2].metric("Overdue", money(r["overdue"]))
    c[3].metric("Invoices with partial payment", int(((m["inv"]["paid"] > 0) & m["inv"]["is_open"]).sum()))
    callout("info", "Reconciliation check",
            f"Invoiced <b>{money(r['total'])}</b> &minus; Received <b>{money(r['paid'])}</b> + Overpayments <b>{money(r['overpaid'])}</b> "
            f"= Outstanding <b>{money(r['total'] - r['paid'] + r['overpaid'])}</b> (system total: <b>{money(r['outstanding'])}</b>).")
    st.markdown("**Invoice ageing (days past due date)**")
    left, right = st.columns([1, 2])
    with left:
        show(ageing, money=["Outstanding"])
    with right:
        fig = go.Figure(go.Bar(x=ageing["Days overdue"], y=ageing["Outstanding"], marker_color="#0f766e"))
        fig.update_layout(height=270, margin=dict(l=48, r=10, t=10, b=28))
        age_event = st.plotly_chart(fig, use_container_width=True, key="rec_ageing_chart",
                                   on_select="rerun", selection_mode="points")
        # Clicking an ageing bar drills into the underlying open invoices.
        try:
            selected_points = age_event.selection.points
            if selected_points:
                point_i = int(selected_points[0].get("point_index", 0))
                if 0 <= point_i < len(ageing):
                    chosen_bucket = str(ageing.iloc[point_i]["Days overdue"])
                    detail = m["open_inv"].copy()
                    if "bucket" in detail.columns:
                        detail = detail[detail["bucket"].astype(str) == chosen_bucket]
                    with st.expander(f"Drill-down: invoices in {chosen_bucket}", expanded=True):
                        show(inv_view(detail), money=["Invoice amount", "Paid so far", "Balance"])
        except Exception:
            pass
    st.markdown("**Interactive receivables filters**")
    fr1, fr2 = st.columns([2, 1])
    retailer_q = fr1.text_input("Search retailer", placeholder="Type a retailer name...", key="ar_search").strip().lower()
    bucket_q = fr2.selectbox("Ageing bucket", ["All"] + BUCKETS, key="ar_bucket")
    ar_bal = m["ret_bal"].copy()
    if retailer_q:
        ar_bal = ar_bal[ar_bal.astype(str).apply(lambda col: col.str.lower().str.contains(retailer_q, na=False)).any(axis=1)]
    ar_inv = m["open_inv"].copy()
    if retailer_q:
        party_col = "party" if "party" in ar_inv.columns else ("retailer" if "retailer" in ar_inv.columns else None)
        if party_col: ar_inv = ar_inv[ar_inv[party_col].astype(str).str.lower().str.contains(retailer_q, na=False)]
    if bucket_q != "All" and "bucket" in ar_inv.columns:
        ar_inv = ar_inv[ar_inv["bucket"].astype(str) == bucket_q]
    with st.expander("Retailer-wise balances | filtered table", expanded=False):
        show(ar_bal, money=["Invoiced", "Paid", "Outstanding", "Overdue"])
    with st.expander("Open invoices | click to expand", expanded=False):
        show(inv_view(ar_inv.sort_values("due_date")), money=["Invoice amount", "Paid so far", "Balance"])

# ---------------------------------------------------------------- PAYABLES
with tab_pay:
    p = m["pay"]
    st.subheader("Payables")
    if "ap_bi" in vis:
        a_, b_ = st.columns([3, 2])
        a_.plotly_chart(vis["ap_bi"], use_container_width=True, key="p_bi")
        b_.plotly_chart(vis["ap_bar"], use_container_width=True, key="p_bar")
    st.caption("This tool only shows what is due. It never makes payments.")
    c = st.columns(3)
    c[0].metric("Total outstanding", money(p["outstanding"]))
    c[1].metric("Overdue bills", money(p["overdue"]))
    c[2].metric("Not yet due", money(p["current"]))
    st.markdown("**Interactive payables filters**")
    supplier_q = st.text_input("Search supplier", placeholder="Type a supplier name...", key="ap_search").strip().lower()
    sup_bal = m["sup_bal"].copy()
    if supplier_q:
        sup_bal = sup_bal[sup_bal.astype(str).apply(lambda col: col.str.lower().str.contains(supplier_q, na=False)).any(axis=1)]
    open_bills_filtered = m["open_bills"].copy()
    if supplier_q:
        party_col = "party" if "party" in open_bills_filtered.columns else ("supplier" if "supplier" in open_bills_filtered.columns else None)
        if party_col: open_bills_filtered = open_bills_filtered[open_bills_filtered[party_col].astype(str).str.lower().str.contains(supplier_q, na=False)]
    with st.expander("Supplier-wise balances | filtered table", expanded=False):
        show(sup_bal, money=["Billed", "Paid", "Outstanding", "Overdue"])
    st.markdown("**Overdue bills**")
    od = open_bills_filtered[open_bills_filtered["days_overdue"] > 0].sort_values("days_overdue", ascending=False)
    with st.expander("Overdue bills | click to expand", expanded=False):
        show(bill_view(od), money=["Bill amount", "Paid so far", "Balance"])
    st.markdown("**Upcoming due dates**")
    up = open_bills_filtered[open_bills_filtered["days_overdue"] == 0].sort_values("due_date")
    with st.expander("Upcoming bills | click to expand", expanded=False):
        show(bill_view(up), money=["Bill amount", "Paid so far", "Balance"])
    if fc is not None:
        st.markdown("**Weekly expected cash going out (from the unified forecast)**")
        wk = fc[["Week", "Total outflows"]].rename(columns={"Total outflows": "Total"})
        fig = go.Figure(go.Bar(x=wk["Week"], y=wk["Total"], marker_color="#b42318"))
        fig.update_layout(height=270, margin=dict(l=48, r=10, t=10, b=28))
        st.plotly_chart(fig, use_container_width=True, key="pay_weekly_chart")

# ---------------------------------------------------------------- FORECAST
with tab_fc:
    st.subheader("Cash forecast: next 13 weeks and 28 days")
    if gated:
        st.warning(GATE_MSG)
        st.info(f"Your data covers {months:.1f} months. Forecasting switches on automatically at 6 months; collection and payment priorities stay available.")
    else:
        lvl, why = trust_level(res, months)
        callout({"High": "ok", "Medium": "warn", "Low": "danger"}[lvl], f"How much can you trust this forecast? {lvl}", "<br>".join(why))
        worst = fc.loc[low_i]
        bad = dd[dd["Closing cash"] < threshold]
        callout("danger" if len(bad) else "info", "Shortage early warning (next 28 days)",
                f"Cash is first expected to fall below your minimum on <b>{bad.iloc[0]['Date']:%d %b %Y}</b>." if len(bad) else "No shortage day is expected in the next 28 days.")
        callout("warn" if n_short else "info", "In simple words",
                f"Cash is expected to be lowest at <b>{money(worst['Closing cash'])}</b> in <b>{worst['Week']}</b> (week starting {worst['Week start']:%d %b}). "
                + (f"It is below your minimum of <b>{money(threshold)}</b> in <b>{n_short}</b> of 13 weeks. See the Action plan tab." if n_short else
                   f"It stays above your minimum of <b>{money(threshold)}</b> in all 13 weeks.") + f" After 28 days: <b>{money(dd['Closing cash'].iloc[-1])}</b>.")
        k = st.columns(4)
        k[0].metric("Engine", "Ledger + ML + seasonal")
        k[1].metric("Walk-forward accuracy", "n/a" if ml["acc"] is None else f"{ml['acc']:.0f}%")
        k[2].metric("Lowest cash (13 weeks)", money(float(fc["Closing cash"].min())))
        k[3].metric("Weeks below minimum", f"{n_short} of 13")
        forecast_event = st.plotly_chart(vis["forecast"], use_container_width=True, key="fc_main",
                                          on_select="rerun", selection_mode="points")
        try:
            forecast_points = forecast_event.selection.points
            if forecast_points:
                week_index = int(forecast_points[0].get("point_index", 0))
                if 0 <= week_index < len(fc):
                    selected_week = fc.iloc[week_index]
                    st.info(f"Drill-down {selected_week['Week']}: expected inflows {money(float(selected_week.get('Total inflows', selected_week.get('Inflows', 0))))}, "
                            f"outflows {money(float(selected_week.get('Total outflows', selected_week.get('Outflows', 0))))}, "
                            f"closing cash {money(float(selected_week['Closing cash']))}.")
        except Exception:
            pass
        a, b = st.columns(2)
        a.plotly_chart(vis["heat"], use_container_width=True, key="fc_heat")
        b.plotly_chart(vis["stress"], use_container_width=True, key="fc_stress")
        w = res["weights"]
        st.caption("Blend weights from walk-forward error: " + (", ".join(f"{k_} {100 * v / sum(w.values()):.0f}%" for k_, v in w.items()) if w else "equal"))
        with st.expander("Add payments or receipts you already know about (one-offs only)"):
            ed = st.data_editor(st.session_state["known_df"], num_rows="dynamic", hide_index=True, key="known_editor", column_config={
                "Date": st.column_config.DateColumn("Date", format="DD MMM YYYY"), "Description": st.column_config.TextColumn("What is it?"),
                "Type": st.column_config.SelectboxColumn("Type", options=["Money out", "Money in"], default="Money out"),
                "Amount": st.column_config.NumberColumn("Amount", min_value=0.0, format="%.0f")})
            if ed.astype(str).values.tolist() != st.session_state["known_df"].astype(str).values.tolist():
                st.session_state["known_df"] = ed.reset_index(drop=True)
                st.session_state.pop("known_editor", None)
                st.rerun()
        with st.expander("What-if scenarios"):
            c1, c2, c3 = st.columns(3)
            dl = c1.slider("Customers pay later by (days)", 0, 45, 0)
            ai = c2.slider("Money in change (%)", -30, 30, 0)
            ao = c3.slider("Money out change (%)", -30, 30, 0)
            sh = np.interp(np.arange(H) - dl / 7, np.arange(H), res["inflow"], left=0.0)
            scn = res["opening"] + np.cumsum(sh * (1 + ai / 100) - res["outflow"] * (1 + ao / 100))
            sf = go.Figure([go.Scatter(x=fc["Week"], y=res["cash"], name="Base forecast", line=dict(color=INK, width=2)),
                            go.Scatter(x=fc["Week"], y=scn, name="Scenario", line=dict(color=CORAL, width=2.5))])
            sf.add_hline(y=threshold, line_dash="dash", line_color="#5c7579")
            st.plotly_chart(_lay(sf, 270), use_container_width=True, key="fc_scn")
            st.write(f"Lowest cash in this scenario: **{money(float(scn.min()))}** (base forecast: {money(float(res['cash'].min()))}).")
        with st.expander("Why is a week high or low?"):
            wsel = st.selectbox("Week", list(range(1, 14)), index=low_i, format_func=lambda w_: f"W{w_} (starts {fc.loc[w_ - 1, 'Week start']:%d %b})", key="exp_week")
            i_ = wsel - 1
            show(pd.DataFrame({"Component": ["A: ledger", "B: gradient boosting", "C: seasonal"], "Net cash flow": [res["comp"][k_][i_] for k_ in "ABC"]}), money=["Net cash flow"])
        with st.expander("Forecast tables, accuracy and assumptions"):
            show(ml["path"].rename(columns={"Chance": "Chance below minimum %"}), money=["Inflow", "Outflow", "Net", "Closing", "P10", "P90"], dec1=["Chance below minimum %"])
            show(dd, money=["Inflows", "Outflows", "Net", "Closing cash", "P10", "P90"], dec1=["Chance %"])
            show(ml["tbl"], money=["Avg weekly miss"], dec1=["Accuracy %"])

# ---------------------------------------------------------------- ACTION PLAN
with tab_act:
    st.subheader("Action plan")
    st.caption("Steps worked out from the forecast and your open invoices and bills. This tool never sends money or messages by itself.")
    if gated:
        st.warning(GATE_MSG)
    elif act["need"] > 0:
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
        if lang == "Urdu":
            st.markdown("<style>textarea {font-family:'Noori Nastaleeq','Noto Nastaliq Urdu',serif !important; direction:rtl; text-align:right;}</style>", unsafe_allow_html=True)
        use_ai = st.checkbox("Let AI polish the wording (uses your Groq key)", key="rem_ai")
        txt = st.text_area("Message (edit before sending)", reminder_text(m, who, lang, tone, cur, biz, get_api_key() if use_ai else None),
                           height=190, key=f"rem_{who}_{lang}_{tone}_{use_ai}")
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
    callout("info", "Macro stress score", f"Stress score <b>{stress * 100:.0f}%</b> (40% inflation, 30% PKR weakness, 30% news).")
    st.number_input("Override inflation % with the latest PBS monthly CPI (0 = use World Bank)", min_value=0.0, step=0.5, key="cpi_override")
    if mc["news"]:
        show(pd.DataFrame(mc["news"])[["Source", "Headline", "Signal"]].rename(columns={"Signal": "Risk signal"}))
    for note in mc["notes"]:
        st.caption(note)

# ---------------------------------------------------------------- ROMAN URDU SUMMARY
with tab_summary:
    st.subheader("Business ki mukammal Roman Urdu summary")
    roman_summary = build_roman_urdu_summary(cur, opening, months, gated, prio, res, threshold, m, act)
    st.markdown(f'<div class="roman-summary">{htmllib.escape(roman_summary)}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- REPORT
with tab_rep:
    st.subheader("Excel report")
    st.write("Sheets: Summary, Forecast 13 weeks, Forecast 28 days, Accuracy, Collect first, Delay bills, Receivables, Retailer Balances, Payables, Supplier Balances, Macro news.")
    if st.session_state["synthetic"]:
        st.warning("The report will be based on SYNTHETIC data. Do not present it as real performance.")
    exp1, exp2 = st.columns(2)
    exp1.download_button("Download Excel report", data=report_bytes,
                         file_name="cashflow_ai_report.xlsx",
                         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    try:
        pdf_bytes = build_pdf_report(ctx)
        exp2.download_button("Download PDF executive report", data=pdf_bytes,
                             file_name="cashflow_ai_executive_report.pdf", mime="application/pdf",
                             use_container_width=True)
    except ImportError:
        exp2.warning("PDF export needs reportlab. Add reportlab>=4.0.0 to requirements.txt to enable it.")
