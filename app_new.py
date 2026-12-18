"""
CashFlow AI – FMCG Distributor Edition  (hackathon MVP, single file)

Know when your money will arrive, when your payments are due,
and when your business may run short of cash.

HOW THE FILE IS ORGANISED
  1. Constants & settings          (change the Groq model name here)
  2. Data validation               (clean_table, cross_checks)
  3. Calculation functions         (deterministic: Pandas/NumPy only, NO AI)
  4. Forecast & scenarios          (13-week cash flow + 4-week daily view)
  5. Synthetic sample data
  6. AI helpers (Groq)             (the AI only explains numbers calculated above)
  7. Excel report
  8. Streamlit user interface
"""
import html as htmllib
import io
import math
import re
import xml.etree.ElementTree as ET
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components
try:
    from sklearn.linear_model import Ridge
except Exception:
    Ridge = None

# =====================================================================
# 1. CONSTANTS & SETTINGS
# =====================================================================
GROQ_MODEL = "openai/gpt-oss-120b"   # <- if Groq renames the model, change it here only

HORIZON_WEEKS = 13          # forecast length
DAILY_DAYS = 28             # day-by-day view covers the first 4 weeks
OPEN_TOL = 1.0              # balances of 1 currency unit or less count as fully paid
MIN_HISTORY = 3             # settled credit invoices needed to trust a retailer's own history
HIGH_DELAY, MED_DELAY = 20, 7          # average delay (days) thresholds for risk
HIGH_LATE, MED_LATE = 0.60, 0.30       # late-payment-rate thresholds for risk
TREND_DAYS = 5              # recent-vs-earlier delay change (days) to call a trend
OVERDUE_CATCHUP_DAYS = {"Low": 7, "Medium": 14, "High": 28}  # overdue invoices: assumed days from today to collection
SUPPLIER_CATCHUP_DAYS = 7   # overdue supplier bills: assumed days from today to payment
RUNRATE_WEEKS = 8           # weeks of history used for the weekly sales / purchases run-rate
OPEX_WEEKS = 13             # weeks of history used for the weekly operating-expense average
BUCKETS = ["Not yet due", "1-30 days", "31-60 days", "61-90 days", "90+ days"]

DISCLAIMER = ("Forecast accuracy has NOT been back-tested. Treat this forecast as a decision-support "
              "estimate built from your own records, not as a guarantee.")
DAILY_NOTE = ("Day-by-day view (first 4 weeks only): each open invoice is spread evenly over the retailer's own P25-P75 payment-delay window "
              "(new retailers use the wide portfolio window); supplier bills fall on their expected date; fixed monthly costs (salary, rent, utilities...) "
              "fall on their usual day of the month; new sales follow the day-of-week pattern of the last 26 weeks. "
              "Shaded band = 80% range, bars = chance cash is below the minimum. These are estimates, not exact days.")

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
SCENARIO_DEFAULT = dict(delay_days=0, mult_existing=1.0, mult_new=1.0, mult_supplier=1.0, mult_opex=1.0)
SCENARIOS = {
    "Base case": {},
    "Retailer payments delayed 7 days": dict(delay_days=7),
    "Collections reduced 20% (existing receivables)": dict(mult_existing=0.8),
    "Supplier payments +10%": dict(mult_supplier=1.1),
    "Sales collections reduced 15% (new sales)": dict(mult_new=0.85),
    "Operating expenses +10%": dict(mult_opex=1.1),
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


def port_quantiles(inv):
    """Portfolio payment delay (days vs due date) of settled credit invoices: (P25, median, P75)."""
    c = inv[~inv["is_cash"] & inv["settled_date"].notna()]
    if not len(c):
        return 0.0, 0.0, 7.0
    d = (c["settled_date"] - c["due_date"]).dt.days
    return float(d.quantile(.25)), float(d.median()), float(d.quantile(.75))


def behaviour(inv, asof):
    """Retailer payment behaviour (credit invoices only). Returns (table, portfolio_median_delay, portfolio_median_days)."""
    credit = inv[~inv["is_cash"]]
    done_all = credit[credit["settled_date"].notna()]
    port_delay = float((done_all["settled_date"] - done_all["due_date"]).dt.days.median()) if len(done_all) else 0.0
    port_days = float((done_all["settled_date"] - done_all["doc_date"]).dt.days.median()) if len(done_all) else 30.0
    pq25, _, pq75 = port_quantiles(inv)      # new retailers use the conservative (P75) portfolio delay
    rows = []
    for party, g in credit.groupby("party"):
        done = g[g["settled_date"].notna()].sort_values("settled_date")
        dtp = (done["settled_date"] - done["doc_date"]).dt.days      # days to pay
        dly = (done["settled_date"] - done["due_date"]).dt.days      # delay vs due date (negative = early)
        overdue_open = g[g["is_open"] & (g["days_overdue"] > 0)]
        n_obs = len(done) + len(overdue_open)
        late_rate = (int((dly > 0).sum()) + len(overdue_open)) / n_obs if n_obs else 0.0
        limited = len(done) < MIN_HISTORY
        avg_delay = float(dly.mean()) if len(done) else np.nan
        # recent trend: last 3 settled invoices vs the earlier ones
        if len(done) >= 5:
            diff = dly.iloc[-3:].mean() - dly.iloc[:-3].mean()
            trend = "Worsening" if diff >= TREND_DAYS else ("Improving" if diff <= -TREND_DAYS else "Stable")
        else:
            trend = "Not enough history"
        # documented risk rules
        if limited:
            worst = overdue_open["days_overdue"].max() if len(overdue_open) else 0
            risk = "High" if worst > 30 else "Medium"
        elif avg_delay >= HIGH_DELAY or late_rate >= HIGH_LATE:
            risk = "High"
        elif avg_delay >= MED_DELAY or late_rate >= MED_LATE or trend == "Worsening":
            risk = "Medium"
        else:
            risk = "Low"
        rows.append({"Retailer": party, "Settled credit invoices": len(done),
                     "Avg days to pay": float(dtp.mean()) if len(done) else np.nan,
                     "Median days to pay": float(dtp.median()) if len(done) else np.nan,
                     "Avg delay (days)": avg_delay, "Late-payment rate": late_rate,
                     "Recent trend": trend,
                     "History basis": "New - estimate only" if limited else "Own history",
                     "Risk": risk,
                     "_exp_delay": pq75 if limited else float(dly.median()),
                     "_p25": pq25 if limited else float(dly.quantile(.25)),
                     "_p75": pq75 if limited else float(dly.quantile(.75))})
    cols = ["Retailer", "Settled credit invoices", "Avg days to pay", "Median days to pay", "Avg delay (days)",
            "Late-payment rate", "Recent trend", "History basis", "Risk", "_exp_delay", "_p25", "_p75"]
    return pd.DataFrame(rows, columns=cols), port_delay, port_days


def expected_receipts(inv, beh, port_delay, asof):
    """Expected collection date for every open invoice."""
    o = inv[inv["is_open"]].copy()
    bmap = beh.set_index("Retailer")
    o["risk"] = o["party"].map(bmap["Risk"]).fillna("Medium")
    o["exp_delay"] = o["party"].map(bmap["_exp_delay"]).fillna(port_delay)
    o["exp_delay"] = pd.to_numeric(o["exp_delay"], errors="coerce").fillna(port_delay).astype(float)
    pq25, _, pq75 = port_quantiles(inv)
    o["p25"] = pd.to_numeric(o["party"].map(bmap["_p25"]), errors="coerce").fillna(pq25).astype(float)   # delay window (own history)
    o["p75"] = pd.to_numeric(o["party"].map(bmap["_p75"]), errors="coerce").fillna(pq75).astype(float)
    raw = o["due_date"] + pd.to_timedelta(o["exp_delay"].round().astype(int), unit="D")
    fallback = asof + pd.to_timedelta(o["risk"].map(OVERDUE_CATCHUP_DAYS).fillna(14).astype(int), unit="D")
    o["expected_date"] = pd.to_datetime(raw.mask(raw <= asof, fallback))   # already-passed dates -> catch-up window
    o["week"] = ((o["expected_date"] - asof).dt.days // 7).astype(int)
    return o


def prepare(data, as_of, include_new):
    """Runs all calculations once and returns one dictionary `m` used by every tab."""
    asof = pd.Timestamp(as_of).normalize()
    sales = data["sales"].rename(columns={"invoice_id": "doc_id", "retailer": "party", "invoice_date": "doc_date"})
    cpay = data["cust_pay"].rename(columns={"invoice_id": "doc_id", "retailer": "party"})
    bl = data["bills"].rename(columns={"bill_id": "doc_id", "supplier": "party", "bill_date": "doc_date"})
    spay = data["sup_pay"].rename(columns={"bill_id": "doc_id", "supplier": "party"})

    ignored = int((data["sales"]["invoice_date"] > asof).sum() + (data["cust_pay"]["payment_date"] > asof).sum()
                  + (data["bills"]["bill_date"] > asof).sum() + (data["sup_pay"]["payment_date"] > asof).sum()
                  + (data["expenses"]["date"] > asof).sum())

    inv = doc_status(sales, cpay, asof)
    bills = doc_status(bl, spay, asof)
    beh, port_delay, port_days = behaviour(inv, asof)
    open_inv = expected_receipts(inv, beh, port_delay, asof)

    # --- payables: expected payment date = due date + the business's own median payment delay
    sdone = bills[bills["settled_date"].notna()]
    sup_delay = float((sdone["settled_date"] - sdone["due_date"]).dt.days.median()) if len(sdone) else 0.0
    sup_days = float((sdone["settled_date"] - sdone["doc_date"]).dt.days.median()) if len(sdone) else 30.0
    ob = bills[bills["is_open"]].copy()
    raw = ob["due_date"] + pd.to_timedelta(int(round(sup_delay)), unit="D")
    ob["expected_date"] = pd.to_datetime(raw.mask(raw <= asof, asof + pd.Timedelta(days=SUPPLIER_CATCHUP_DAYS)))
    ob["week"] = ((ob["expected_date"] - asof).dt.days // 7).astype(int)

    # --- run-rate of NEW sales and purchases (from the as-of date onward)
    def weekly_rate(df):
        if not len(df):
            return 0.0, 1.0, df
        n = min(RUNRATE_WEEKS, max(1.0, (asof - df["doc_date"].min()).days / 7))
        win = df[df["doc_date"] > asof - pd.Timedelta(days=7 * n)]
        return float(win["amount"].sum() / n), n, win
    weekly_sales, n_s, win_s = weekly_rate(inv)
    weekly_bills, n_b, _ = weekly_rate(bills)
    cash_share = float(win_s.loc[win_s["is_cash"], "amount"].sum() / win_s["amount"].sum()) if win_s["amount"].sum() > 0 else 0.0

    # --- recurring operating expenses: weekly average per category
    ex = data["expenses"][data["expenses"]["date"] <= asof]
    if len(ex):
        n_e = min(OPEX_WEEKS, max(1.0, (asof - ex["date"].min()).days / 7))
        w_ex = ex[ex["date"] > asof - pd.Timedelta(days=7 * n_e)]
        opex_tbl = (w_ex.groupby("category")["amount"].sum() / n_e).reset_index()
        opex_tbl.columns = ["Category", "Weekly average"]
    else:
        n_e, opex_tbl = 1.0, pd.DataFrame(columns=["Category", "Weekly average"])

    # --- fixed monthly costs (one payment per month: salary, rent, utilities...) go on their usual day of the month;
    #     all other costs stay a weekly average spread over 7 days. opex_days[k] = cost on day asof+k (k = 0..90)
    fixed = {}
    for cat, g in ex.groupby("category"):
        per_m = g.groupby(g["date"].dt.to_period("M")).size()
        if len(per_m) >= 2 and per_m.max() == 1:
            fixed[cat] = (int(g["date"].dt.day.median()), float(g.sort_values("date")["amount"].tail(3).mean()))
    var_week = float(opex_tbl.loc[~opex_tbl["Category"].isin(list(fixed)), "Weekly average"].sum())
    opex_days = np.zeros(HORIZON_WEEKS * 7)
    for k in range(len(opex_days)):
        d = asof + pd.Timedelta(days=k)
        opex_days[k] = var_week / 7
        for dom, amt in fixed.values():
            if k > 0 and d.day == min(dom, d.days_in_month):
                opex_days[k] += amt

    # --- day-of-week pattern of sales / purchases (last 26 weeks)
    def dow_w(df):
        win = df[df["doc_date"] > asof - pd.Timedelta(days=182)]
        s = win.groupby(win["doc_date"].dt.weekday)["amount"].sum().reindex(range(7), fill_value=0.0).to_numpy(float)
        return s / s.sum() if s.sum() > 0 else np.full(7, 1 / 7)
    dow_sales, dow_bills = dow_w(inv), dow_w(bills)

    # --- balances per retailer / supplier
    def balances(df, party_name, doc_name):
        t = df.groupby("party").agg(a=("amount", "sum"), b=("paid", "sum"), c=("balance", "sum"),
                                    d=("is_open", "sum")).reset_index()
        t.columns = [party_name, f"{doc_name} total", "Paid", "Outstanding", f"Open {doc_name.lower()}s"]
        od = df[df["days_overdue"] > 0].groupby("party")["balance"].sum()
        t["Overdue"] = t[party_name].map(od).fillna(0.0)
        return t.sort_values("Outstanding", ascending=False).reset_index(drop=True)
    ret_bal = balances(inv, "Retailer", "Invoiced").rename(columns={"Invoiced total": "Invoiced"})
    ret_bal = ret_bal.merge(beh[["Retailer", "Risk"]], on="Retailer", how="left")
    ret_bal["Risk"] = ret_bal["Risk"].fillna("n/a (cash only)")
    ret_bal["Status"] = ret_bal["Retailer"].map(beh.set_index("Retailer")["History basis"]).fillna("Cash only")
    sup_bal = balances(bills, "Supplier", "Billed").rename(columns={"Billed total": "Billed"})

    def totals(df):
        out = float(df["balance"].sum())
        over = float(df.loc[df["days_overdue"] > 0, "balance"].sum())
        return dict(total=float(df["amount"].sum()), paid=float(df["paid"].sum()), overpaid=float(df["overpaid"].sum()),
                    outstanding=out, overdue=over, current=out - over)

    return dict(asof=asof, inv=inv, bills=bills, beh=beh, open_inv=open_inv, open_bills=ob,
                rec=totals(inv), pay=totals(bills), ret_bal=ret_bal, sup_bal=sup_bal,
                port_delay=port_delay, port_days=port_days, port_p75=port_quantiles(inv)[2],
                sup_delay=sup_delay, sup_days=sup_days,
                weekly_sales=weekly_sales, n_sales_weeks=n_s, cash_share=cash_share,
                weekly_bills=weekly_bills, opex_tbl=opex_tbl, opex_week=float(opex_tbl["Weekly average"].sum()),
                opex_days=opex_days, fixed_cats=list(fixed), dow_sales=dow_sales, dow_bills=dow_bills,
                n_opex_weeks=n_e, include_new=include_new, ignored=ignored)


# =====================================================================
# 4. 13-WEEK FORECAST, DAILY VIEW, SHORTAGES, SCENARIOS
# =====================================================================
def weekly_sum(week, amount):
    """Adds amounts into 13 weekly buckets (anything outside the horizon is left out)."""
    arr = np.zeros(HORIZON_WEEKS)
    week = pd.to_numeric(week, errors="coerce")
    amount = pd.to_numeric(amount, errors="coerce").fillna(0.0)
    ok = (week >= 0) & (week < HORIZON_WEEKS)
    if ok.any():
        for w, a in amount[ok].groupby(week[ok]).sum().items():
            arr[int(w)] += float(a)
    return arr


def run_forecast(m, opening, threshold, scn=None):
    """
    Weekly: opening cash + inflows - outflows = closing cash.
    No double counting: every OPEN invoice/bill is counted once (balance after payments);
    projected new sales/purchases only start from the as-of date.
    """
    s = {**SCENARIO_DEFAULT, **(scn or {})}
    W, asof = HORIZON_WEEKS, m["asof"]
    oi, ob = m["open_inv"], m["open_bills"]

    inv_week = (oi["expected_date"] + pd.Timedelta(days=s["delay_days"]) - asof).dt.days // 7
    ex_in = weekly_sum(inv_week, oi["balance"] * s["mult_existing"])           # existing receivables
    ex_out = weekly_sum(ob["week"], ob["balance"] * s["mult_supplier"])        # existing payables

    new_in, new_out = np.zeros(W), np.zeros(W)
    if m["include_new"]:                                                        # run-rate (optional)
        lag_in = int(round(m["port_days"] / 7)) + s["delay_days"] // 7
        lag_out = int(round(m["sup_days"] / 7))
        for w in range(W):
            new_in[w] += m["weekly_sales"] * m["cash_share"]                    # cash sales: same week
            if w + lag_in < W:
                new_in[w + lag_in] += m["weekly_sales"] * (1 - m["cash_share"])  # credit sales: after typical days-to-pay
            if w + lag_out < W:
                new_out[w + lag_out] += m["weekly_bills"]
        new_in, new_out = new_in * s["mult_new"], new_out * s["mult_supplier"]

    opex_w = m["opex_days"][:W * 7].reshape(W, 7).sum(axis=1) * s["mult_opex"]   # fixed costs on their real dates
    rows, cash = [], float(opening)
    for w in range(W):
        start = asof + pd.Timedelta(days=7 * w)
        infl = ex_in[w] + new_in[w]
        outf = ex_out[w] + new_out[w] + opex_w[w]
        close = cash + infl - outf
        rows.append({"Week": f"W{w + 1} ({start:%d %b})", "Week start": start, "Week end": start + pd.Timedelta(days=6),
                     "Opening cash": cash, "Existing collections": ex_in[w], "New-sales collections": new_in[w],
                     "Total inflows": infl, "Open-bill payments": ex_out[w], "New-purchase payments": new_out[w],
                     "Operating expenses": opex_w[w], "Total outflows": outf, "Closing cash": close,
                     "Shortage?": bool(close < threshold)})
        cash = close
    return pd.DataFrame(rows)


def run_daily(m, opening, threshold, ml, days=DAILY_DAYS):
    """Day-by-day cash for the next `days` days (estimate) with an 80% range and chance of falling below the minimum."""
    asof = m["asof"]
    oi, ob = m["open_inv"], m["open_bills"]
    inn, out = np.zeros(days + 1), np.zeros(days + 1)
    half = ((oi["p75"] - oi["p25"]).clip(lower=0) / 2).round().astype(int)
    for exp, h, bal in zip(oi["expected_date"], half, oi["balance"]):      # spread each invoice over the P25-P75 window
        c = (exp - asof).days
        a, b = max(c - h, 1), max(c + h, 1)
        if a > days:
            continue
        inn[a:min(b, days) + 1] += bal / (b - a + 1)
    for exp, bal in zip(ob["expected_date"], ob["balance"]):               # supplier bills on their expected date
        k = (exp - asof).days
        if 1 <= k <= days:
            out[k] += bal
    if m["include_new"]:                                                    # new sales / purchases by day-of-week pattern
        lag_in, lag_out, cs = int(round(m["port_days"])), int(round(m["sup_days"])), m["cash_share"]
        for k in range(1, days + 1):
            wd = (asof + pd.Timedelta(days=k)).weekday()
            sales = m["weekly_sales"] * m["dow_sales"][wd]
            inn[k] += sales * cs
            if k + lag_in <= days:
                inn[k + lag_in] += sales * (1 - cs)
            if k + lag_out <= days:
                out[k + lag_out] += m["weekly_bills"] * m["dow_bills"][wd]
    out += m["opex_days"][:days + 1]                                        # salary / rent / utilities on real dates
    inn[0] = out[0] = 0.0
    net = (inn - out)[1:]
    close = float(opening) + np.cumsum(net)
    sdk = ml["sd"] / math.sqrt(7) * np.sqrt(np.arange(1, days + 1))
    chance = np.array([0.5 * (1 + math.erf(((threshold - mu) / sg) / math.sqrt(2))) if sg > 0 else float(mu < threshold)
                       for mu, sg in zip(close, sdk)]) * 100
    dates = [asof + pd.Timedelta(days=k) for k in range(1, days + 1)]
    return pd.DataFrame({"Date": dates, "Day": [d.strftime("%a") for d in dates], "Opening cash": close - net,
                         "Inflows": inn[1:], "Outflows": out[1:], "Closing cash": close,
                         "P10": close - 1.28 * sdk, "P90": close + 1.28 * sdk, "Chance %": chance,
                         "Shortage?": close < threshold})


def shortage_items(m, fc):
    """For each shortage week: the supplier bills and retailer invoices expected in that week."""
    out = {}
    for i in fc.index[fc["Shortage?"]]:
        b = m["open_bills"][m["open_bills"]["week"] == i].sort_values("balance", ascending=False)
        r = m["open_inv"][m["open_inv"]["week"] == i].sort_values("balance", ascending=False)
        out[int(i)] = (b, r)
    return out


def scenario_table(m, opening, threshold):
    rows, curves = [], {}
    for name, ov in SCENARIOS.items():
        fc = run_forecast(m, opening, threshold, ov)
        lo = float(fc["Closing cash"].min())
        rows.append({"Scenario": name, "Lowest closing cash": lo,
                     "Week of lowest": fc.loc[fc["Closing cash"].idxmin(), "Week"],
                     "Weeks below threshold": int(fc["Shortage?"].sum()),
                     "Closing cash W13": float(fc["Closing cash"].iloc[-1]),
                     "Largest shortfall": max(0.0, threshold - lo)})
        curves[name] = fc
    return pd.DataFrame(rows), curves


def assumptions_list(m, opening, threshold, cur):
    a = [
        f"Opening cash ({cur} {opening:,.0f}) is the real cash balance on the as-of date ({m['asof']:%d %b %Y}); the forecast covers 13 weeks of 7 days from that date.",
        "Records dated after the as-of date are ignored. Only payments matched to an invoice/bill are used.",
        "Existing receivables: each open invoice's remaining balance (after partial payments) is collected on: due date + the retailer's MEDIAN historical delay. "
        f"Retailers with fewer than {MIN_HISTORY} settled credit invoices use the conservative portfolio 75th-percentile delay ({m['port_p75']:.0f} days) and are flagged 'New - estimate only'.",
        "If that date has already passed, collection is assumed within "
        f"{OVERDUE_CATCHUP_DAYS['Low']}/{OVERDUE_CATCHUP_DAYS['Medium']}/{OVERDUE_CATCHUP_DAYS['High']} days of the as-of date for Low/Medium/High-risk retailers.",
        "Cash sales (due date = invoice date) are excluded from retailer behaviour statistics. Statistics use settled invoices (plus open overdue ones for the late-payment rate), "
        "so they may understate delays of slow payers.",
        f"Existing payables: each open bill balance is paid on: due date + the business's own median payment delay ({m['sup_delay']:.0f} days); "
        f"overdue bills are assumed paid {SUPPLIER_CATCHUP_DAYS} days after the as-of date. Payments are NOT automated.",
        f"Operating expenses: average weekly amount per category over the last {m['n_opex_weeks']:.0f} weeks = {cur} {m['opex_week']:,.0f} per week for variable costs; "
        f"monthly fixed costs ({', '.join(m['fixed_cats']) or 'none found'}) are placed on their usual day of the month.",
    ]
    if m["include_new"]:
        a.append(f"Projected NEW sales (run-rate ON): {cur} {m['weekly_sales']:,.0f} per week (average of the last {m['n_sales_weeks']:.0f} weeks); "
                 f"{m['cash_share']:.0%} are cash sales collected the same week, the rest are collected after the typical days-to-pay ({m['port_days']:.0f} days).")
        a.append(f"Projected NEW supplier purchases (run-rate ON): {cur} {m['weekly_bills']:,.0f} per week, paid after the typical payment time ({m['sup_days']:.0f} days).")
    else:
        a.append("Run-rate OFF: only invoices/bills that already exist are forecast; no new sales or purchases are assumed.")
    a += ["No double counting: each open invoice/bill is counted once at its remaining balance; projected new sales/purchases start from the as-of date.",
          "Not included: tax, loans, capital purchases, owner drawings or other items that are not in the uploaded expenses.",
          f"Minimum cash threshold: {cur} {threshold:,.0f}. Weeks whose closing cash is below it are flagged.",
          "Scenarios: 'Collections reduced 20%' applies to existing receivables; 'Sales collections reduced 15%' applies to collections of projected new sales (needs run-rate ON); "
          "'Retailer payments delayed 7 days' shifts both by one week.",
          DAILY_NOTE, DISCLAIMER]
    return a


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


def load_sample():
    """Button callback: load synthetic data and tune opening cash / threshold so the demo shows a shortage."""
    today = date.today()
    data = make_sample(today)
    m = prepare(data, today, True)
    thr = 1_000_000.0
    lowest = float(run_forecast(m, 0.0, thr)["Closing cash"].min())    # lowest balance if we started with zero cash
    opening = 0.4 * thr - lowest                                        # start so the low point ends BELOW the threshold
    if opening < 0:
        opening, thr = 0.0, lowest + 500_000.0
    st.session_state.update(sample=data, synthetic=True, asof=today, include_new=True, chat=[], insights="",
                            opening_cash=float(round(opening, -4)), min_cash=float(round(thr, -4)),
                            biz_name="Demo Distributors (SYNTHETIC)", currency="PKR")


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
6. The forecast has not been back-tested; remind the user of this when talking about the future. If the data is marked SYNTHETIC, say it is demo data.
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


def build_context(c):
    """Builds the AI prompt context ONLY from calculated results."""
    m, fc = c["m"], c["fc"]
    r, p = m["rec"], m["pay"]
    L = [f"[Workspace] Business: {c['biz']}. Currency: {c['cur']}. As-of date: {m['asof']:%Y-%m-%d}. Opening cash: {c['opening']:,.0f}. "
         f"Minimum cash threshold: {c['threshold']:,.0f}. Data type: {'SYNTHETIC demo data (not real)' if c['synthetic'] else 'user-uploaded data'}. "
         f"Forecast not back-tested.",
         f"[Receivables] Invoiced {r['total']:,.0f}; received {r['paid']:,.0f}; outstanding {r['outstanding']:,.0f} "
         f"(current {r['current']:,.0f}, overdue {r['overdue']:,.0f}).",
         "[Ageing of open invoices by days overdue]\n" + csv_text(c["ageing"]),
         "[Retailer balances and risk]\n" + csv_text(m["ret_bal"][["Retailer", "Outstanding", "Overdue", "Risk", "Status"]], 25),
         "[Retailer payment behaviour]\n" + csv_text(m["beh"].assign(**{"Late-payment %": (m["beh"]["Late-payment rate"] * 100).round(0)})
                                                      [["Retailer", "Avg delay (days)", "Late-payment %", "Recent trend", "Risk"]], 25),
         f"[Payables] Billed {p['total']:,.0f}; paid {p['paid']:,.0f}; outstanding {p['outstanding']:,.0f} (overdue {p['overdue']:,.0f}).",
         "[Supplier balances]\n" + csv_text(m["sup_bal"][["Supplier", "Outstanding", "Overdue"]]),
         "[Forecast: 13 weeks]\n" + csv_text(fc[["Week", "Opening cash", "Total inflows", "Total outflows", "Closing cash", "Shortage?"]]),
         "[Scenarios]\n" + csv_text(c["scn"])]
    if c["items"]:
        parts = []
        for w, (b, rr) in list(c["items"].items())[:4]:
            parts.append(f"{fc.loc[w, 'Week']}: closing cash {fc.loc[w, 'Closing cash']:,.0f}. Supplier bills expected: "
                         + "; ".join(f"{x.party} {x.balance:,.0f}" for x in b.head(5).itertuples())
                         + ". Retailer invoices expected: "
                         + "; ".join(f"{x.party} {x.balance:,.0f} ({x.risk} risk)" for x in rr.head(5).itertuples()))
        L.append("[Shortage alerts]\n" + "\n".join(parts))
    else:
        L.append("[Shortage alerts] No week is projected below the minimum threshold.")
    L.append(c.get("extra", ""))
    L.append("[Assumptions]\n" + "\n".join(c["assumptions"]))
    return "\n\n".join(L)


# =====================================================================
# 7. EXCEL REPORT
# =====================================================================
def tidy(df):
    d = df.copy()
    for col in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[col]):
            d[col] = d[col].dt.strftime("%Y-%m-%d")
    return d


def build_report(c):
    m, fc = c["m"], c["fc"]
    r, p = m["rec"], m["pay"]
    lo = fc["Closing cash"].min()
    summary = pd.DataFrame([
        ("Business", c["biz"]), ("Currency", c["cur"]), ("As-of date", f"{m['asof']:%Y-%m-%d}"),
        ("Data type", "SYNTHETIC demo data - not real" if c["synthetic"] else "User-uploaded data"),
        ("Opening cash", c["opening"]), ("Minimum cash threshold", c["threshold"]),
        ("Receivables: invoiced", r["total"]), ("Receivables: received", r["paid"]),
        ("Receivables: outstanding", r["outstanding"]), ("Receivables: overdue", r["overdue"]),
        ("Payables: outstanding", p["outstanding"]), ("Payables: overdue", p["overdue"]),
        ("Lowest projected closing cash", lo), ("Week of lowest cash", fc.loc[fc["Closing cash"].idxmin(), "Week"]),
        ("Weeks below threshold", int(fc["Shortage?"].sum())), ("Note", DISCLAIMER)], columns=["Item", "Value"])
    rows = []
    for w, (b, rr) in c["items"].items():
        for x in b.itertuples():
            rows.append((fc.loc[w, "Week"], fc.loc[w, "Closing cash"], "Supplier bill", x.doc_id, x.party, x.balance, f"{x.expected_date:%Y-%m-%d}"))
        for x in rr.itertuples():
            rows.append((fc.loc[w, "Week"], fc.loc[w, "Closing cash"], "Retailer invoice", x.doc_id, x.party, x.balance, f"{x.expected_date:%Y-%m-%d}"))
    alerts = pd.DataFrame(rows, columns=["Week", "Projected closing cash", "Item type", "Reference", "Party", "Amount", "Expected date"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        sheets = {"Summary": summary, "Forecast": tidy(fc), "Daily 4 weeks": tidy(c["dd"]), "Shortage Alerts": alerts,
                  "Receivables": tidy(inv_view(m["open_inv"])), "Retailer Balances": m["ret_bal"],
                  "Payment Behaviour": m["beh"].drop(columns=["_exp_delay", "_p25", "_p75"]), "Payables": tidy(bill_view(m["open_bills"])),
                  "Supplier Balances": m["sup_bal"], "Scenarios": c["scn"],
                  "Assumptions": pd.DataFrame({"Assumption": c["assumptions"]}), "Backtest": c["ml"]["tbl"],
                  "Cash chance by week": c["ml"]["path"], "Macro news": pd.DataFrame(c["mc"]["news"], columns=["Source", "Headline", "Signal", "Link"])}
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:                       # simple column widths
            for col in ws.columns:
                width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in col)
                ws.column_dimensions[col[0].column_letter].width = min(60, width + 2)
    return buf.getvalue()


# =====================================================================
# 8. STREAMLIT USER INTERFACE
# =====================================================================
def week_label(w):
    return f"W{int(w) + 1}" if w < HORIZON_WEEKS else "After W13"


def inv_view(o):
    d = o[["doc_id", "party", "doc_date", "due_date", "amount", "paid", "balance", "days_overdue", "risk",
           "expected_date", "week"]].copy()
    d["week"] = d["week"].map(week_label)
    d.columns = ["Invoice", "Retailer", "Invoice date", "Due date", "Invoice amount", "Paid so far", "Balance",
                 "Days overdue", "Collection risk", "Expected collection", "Forecast week"]
    return d


def bill_view(o):
    d = o[["doc_id", "party", "doc_date", "due_date", "amount", "paid", "balance", "days_overdue",
           "expected_date", "week"]].copy()
    d["week"] = d["week"].map(week_label)
    d.columns = ["Bill", "Supplier", "Bill date", "Due date", "Bill amount", "Paid so far", "Balance",
                 "Days overdue", "Expected payment", "Forecast week"]
    return d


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


def forecast_chart(fc, threshold, title="13-week cash forecast", path=None):
    weeks = [str(w) for w in fc["Week"].tolist()]
    inflows = [float(v) for v in pd.to_numeric(fc["Total inflows"], errors="coerce").fillna(0.0).tolist()]
    outflows = [-float(v) for v in pd.to_numeric(fc["Total outflows"], errors="coerce").fillna(0.0).tolist()]
    closing = [float(v) for v in pd.to_numeric(fc["Closing cash"], errors="coerce").fillna(0.0).tolist()]
    thr = float(threshold) if threshold is not None else 0.0

    fig = go.Figure()
    fig.add_bar(x=weeks, y=inflows, name="Inflows", marker_color="#2e8b57")
    fig.add_bar(x=weeks, y=outflows, name="Outflows", marker_color="#d9534f")
    fig.add_trace(go.Scatter(x=weeks, y=closing, name="Closing cash", mode="lines+markers",
                             line=dict(color="#1f3b73", width=3)))
    if path is not None:                                                       # 80% risk band from the ML engine
        fig.add_trace(go.Scatter(x=weeks, y=path["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=weeks, y=path["P10"], line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(31,59,115,.14)", name="80% range",
                                 customdata=path["Chance"], hovertemplate="Low case %{y:,.0f}<br>Chance below minimum %{customdata:.0f}%<extra></extra>"))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=thr, y1=thr,
                  line=dict(color="#b45309", dash="dash"))
    fig.add_annotation(xref="paper", yref="y", x=1, y=thr, text="Minimum cash threshold",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#b45309", size=12))
    fig.update_layout(title=title, barmode="relative", height=380, legend=dict(orientation="h", y=-0.2))
    return fig


def daily_chart(dd, thr):
    """Top: expected daily cash with 80% band and minimum line. Bottom: chance of being below the minimum."""
    x = dd["Date"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
    fig.add_scatter(x=x, y=dd["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip", row=1, col=1)
    fig.add_scatter(x=x, y=dd["P10"], line=dict(width=0), fill="tonexty", fillcolor="rgba(11,107,79,.16)", name="80% range", row=1, col=1)
    fig.add_scatter(x=x, y=dd["Closing cash"], mode="lines+markers", name="Expected cash", line=dict(color="#0b3d2e", width=3), row=1, col=1)
    fig.add_hline(y=thr, line_dash="dash", line_color="#b3261e", annotation_text="Minimum cash", row=1, col=1)
    ch = dd["Chance %"].round(0)
    fig.add_bar(x=x, y=ch, name="Chance below minimum", row=2, col=1,
                marker_color=["#b3261e" if v >= 50 else "#d9a400" if v >= 20 else "#2e7d6b" for v in ch])
    fig.update_yaxes(range=[0, 105], ticksuffix="%", row=2, col=1)
    fig.update_layout(height=520, legend=dict(orientation="h", y=-0.1), margin=dict(t=20, l=12, r=12, b=10))
    return fig


# =====================================================================
# 9. BACK-TEST + ML MODELS, MACRO SIGNALS, ALL-IN-ONE DASHBOARD
# =====================================================================
def _wk(df, col, start, n):
    """Cash per week for n weeks after `start`; week k = (start+7k, start+7k+7]."""
    d = df[(df[col] > start) & (df[col] <= start + pd.Timedelta(days=7 * n))]
    k = ((d[col] - start).dt.days - 1) // 7
    return d.groupby(k)["amount"].sum().reindex(range(n), fill_value=0.0).to_numpy(float)


def realised(data, origin, h):
    return (_wk(data["cust_pay"], "payment_date", origin, h),
            _wk(data["sup_pay"], "payment_date", origin, h) + _wk(data["expenses"], "date", origin, h))


@st.cache_data(show_spinner="Back-testing the forecast on your own history...")
def backtest_rules(data, asof, h=4, origins=8):
    """Re-runs the invoice-by-invoice engine at past dates and compares it with what really happened."""
    rows, first = [], data["sales"]["invoice_date"].min()
    for k in range(h, h + origins):
        o = asof - pd.Timedelta(days=7 * k)
        if (o - first).days < 49:
            break
        try:
            f = run_forecast(prepare(data, o, True), 0.0, 0.0)
        except Exception:
            continue
        ai, ao = realised(data, o, h)
        for w in range(h):
            rows.append(dict(Origin=o, Week=w + 1, pred_in=float(f["Total inflows"][w]), act_in=float(ai[w]),
                             pred_out=float(f["Total outflows"][w]), act_out=float(ao[w])))
    return pd.DataFrame(rows)


def fc_models(hist, h):
    out = {"Average of last 4 weeks": np.full(h, hist[-4:].mean())}
    lvl = hist[0]
    for v in hist[1:]:
        lvl = 0.35 * v + 0.65 * lvl
    out["Smoothed trend (EWMA)"] = np.full(h, lvl)
    if Ridge is not None and len(hist) >= 10:
        sc, L = max(float(hist.mean()), 1.0), 4
        X = np.array([hist[i - L:i] for i in range(L, len(hist))]) / sc
        mdl = Ridge(alpha=1.0).fit(X, hist[L:] / sc)
        buf, pr = list(hist[-L:]), []
        for _ in range(h):
            p = max(float(mdl.predict(np.array([buf[-L:]]) / sc)[0] * sc), 0.0)
            pr.append(p)
            buf.append(p)
        out["Ridge lag model (ML)"] = np.array(pr)
    out["ML blend (average)"] = np.mean(list(out.values()), axis=0)
    return out


def score(pi, ai, po, ao):
    pi, ai, po, ao = [np.asarray(a, float) for a in (pi, ai, po, ao)]
    den = ai.sum() + ao.sum()
    acc = 100 * max(0.0, 1 - (np.abs(pi - ai).sum() + np.abs(po - ao).sum()) / den) if den > 0 else np.nan
    return dict(acc=acc, ein=100 * np.abs(pi - ai).sum() / ai.sum() if ai.sum() > 0 else np.nan,
                eout=100 * np.abs(po - ao).sum() / ao.sum() if ao.sum() > 0 else np.nan,
                errs=(pi - po) - (ai - ao), n=len(ai))


def ml_engine(data, m, fc, opening, threshold):
    """Back-tests every candidate model on past weeks, keeps the most accurate, and returns its cash path with a risk band."""
    asof, h, W = m["asof"], 4, HORIZON_WEEKS
    pin_r, pout_r = fc["Total inflows"].to_numpy(float), fc["Total outflows"].to_numpy(float)
    cand, rows = {}, pd.DataFrame()
    try:
        rows = backtest_rules(data, asof, h)
        if len(rows):
            cand["Invoice-by-invoice engine"] = dict(**score(rows.pred_in, rows.act_in, rows.pred_out, rows.act_out), pin=pin_r, pout=pout_r)
            fi = lambda d: float(np.clip(d.act_in.sum() / d.pred_in.sum(), .5, 1.5)) if d.pred_in.sum() > 0 else 1.0
            fo = lambda d: float(np.clip(d.act_out.sum() / d.pred_out.sum(), .5, 1.5)) if d.pred_out.sum() > 0 else 1.0
            if rows["Origin"].nunique() >= 3:          # learned correction, tested leave-one-origin-out (no cheating)
                parts = []
                for o in rows["Origin"].unique():
                    tr, te = rows[rows["Origin"] != o], rows[rows["Origin"] == o]
                    parts.append(pd.DataFrame(dict(pi=te.pred_in * fi(tr), ai=te.act_in, po=te.pred_out * fo(tr), ao=te.act_out)))
                p = pd.concat(parts)
                cand["Engine + learned correction (ML)"] = dict(**score(p.pi, p.ai, p.po, p.ao), pin=pin_r * fi(rows), pout=pout_r * fo(rows))
    except Exception:
        pass
    try:
        first = min(data["cust_pay"]["payment_date"].min(), data["expenses"]["date"].min())
        n = int((asof - first).days // 7)
        if n >= 14:
            start = asof - pd.Timedelta(days=7 * n)
            cin = _wk(data["cust_pay"], "payment_date", start, n)
            cout = _wk(data["sup_pay"], "payment_date", start, n) + _wk(data["expenses"], "date", start, n)
            acc = {}
            for k in range(h, h + 8):
                if n - k < 8:
                    break
                a, b = fc_models(cin[:n - k], h), fc_models(cout[:n - k], h)
                for nm in a:
                    acc.setdefault(nm, []).append((a[nm], cin[n - k:n - k + h], b[nm], cout[n - k:n - k + h]))
            fa, fb = fc_models(cin, W), fc_models(cout, W)
            for nm, L in acc.items():
                pi, ai, po, ao = (np.concatenate([t[i] for t in L]) for i in range(4))
                cand[nm] = dict(**score(pi, ai, po, ao), pin=fa[nm], pout=fb[nm])
    except Exception:
        pass
    cand = {k: v for k, v in cand.items() if not np.isnan(v["acc"])}
    if cand:
        best = max(cand, key=lambda k: cand[k]["acc"])
        c = cand[best]
        pin, pout, acc_b = c["pin"], c["pout"], float(c["acc"])
        sd = float(np.std(c["errs"])) if len(c["errs"]) > 2 else 0.0
    else:
        best, pin, pout, acc_b, sd = "Invoice-by-invoice engine (not back-tested: too little history)", pin_r, pout_r, None, 0.0
    assumed = not sd > 0
    if assumed:
        sd = 0.15 * float(np.mean(pin + pout))
    net = pin - pout
    mean = opening + np.cumsum(net)
    sdw = sd * np.sqrt(np.arange(1, W + 1))
    prob = np.array([0.5 * (1 + math.erf(((threshold - mu) / sg) / math.sqrt(2))) if sg > 0 else float(mu < threshold)
                     for mu, sg in zip(mean, sdw)]) * 100
    path = pd.DataFrame(dict(Week=fc["Week"].values, Net=net, Closing=mean, P10=mean - 1.28 * sdw, P90=mean + 1.28 * sdw, Chance=prob))
    tbl = pd.DataFrame([{"Model": k, "Accuracy %": v["acc"], "Inflow error %": v["ein"], "Outflow error %": v["eout"], "Test weeks": v["n"]}
                        for k, v in cand.items()], columns=["Model", "Accuracy %", "Inflow error %", "Outflow error %", "Test weeks"])
    tbl = tbl.sort_values("Accuracy %", ascending=False).reset_index(drop=True)
    return dict(best=best, acc=acc_b, path=path, tbl=tbl, assumed=assumed, detail=rows, sd=sd)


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

DASH_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:Inter,Segoe UI,system-ui,sans-serif;background:#f5f3ee;color:#14231c;font-size:13px;padding:2px}
.top{display:flex;justify-content:space-between;align-items:center;background:#0b3d2e;color:#f5f3ee;padding:12px 18px;border-bottom:4px solid #b8912f}
.top h1{font-size:18px;letter-spacing:-.2px}.top small{color:#d7cfae;font-size:11.5px}
.pill{display:inline-block;background:#b8912f;color:#14231c;padding:3px 10px;border-radius:12px;font-weight:700;font-size:11px;margin-left:8px}
.kpis{display:grid;grid-template-columns:repeat(8,1fr);gap:10px;margin:12px 0}
.kpi{background:#fff;border:1px solid #d9d5c9;border-top:3px solid #0b3d2e;padding:10px 12px}
.kpi .l{font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;color:#4b5a52;font-weight:700}
.kpi .v{font-size:19px;font-weight:700;margin:4px 0 2px;color:#0b3d2e;letter-spacing:-.02em}.kpi .s{font-size:11px;color:#4b5a52}
.kpi.bad{border-top-color:#b3261e}.kpi.bad .v{color:#b3261e}.kpi.warn{border-top-color:#b8912f}.kpi.warn .v{color:#8a6a12}
.ins{background:#fff;border:1px solid #d9d5c9;border-left:5px solid #b8912f;padding:9px 14px;margin-bottom:12px;display:flex;gap:22px;flex-wrap:wrap}
.ins b{color:#0b3d2e}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:12px}
.card{background:#fff;border:1px solid #d9d5c9;padding:10px 12px;min-width:0}
.card h4{font-size:12.5px;color:#0b3d2e;margin-bottom:6px;display:flex;justify-content:space-between;border-bottom:1px solid #e8e4d8;padding-bottom:5px}
.card h4 span{font-weight:400;color:#6b766f;font-size:11px}
.s3{grid-column:span 3}.s4{grid-column:span 4}.s8{grid-column:span 8}
.news li{list-style:none;padding:5px 0;border-bottom:1px solid #eee;line-height:1.35}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.kpi,.card,.ins,.top{border-radius:12px;box-shadow:0 1px 2px rgba(11,61,46,.05),0 6px 18px rgba(11,61,46,.06)}
@media(max-width:1000px){.card{grid-column:span 12!important}.kpis{grid-template-columns:repeat(2,1fr)}}
"""


def fm(x, cur):
    a = abs(x)
    t = f"{a / 1e6:,.2f}M" if a >= 1e6 else (f"{a / 1e3:,.0f}K" if a >= 1e3 else f"{a:,.0f}")
    return f"{'-' if x < 0 else ''}{cur} {t}"


def dash_html(c):
    m, fc, ml, mc, cur, thr, op = c["m"], c["fc"], c["ml"], c["mc"], c["cur"], c["threshold"], c["opening"]
    r, p, path, stress = m["rec"], m["pay"], c["ml"]["path"], c["stress"]
    wk = path["Week"].str.split(" ").str[0].tolist()
    G, GOLD, RED, TEAL = "#0b3d2e", "#b8912f", "#b3261e", "#2e7d6b"

    def fh(fig, h, top=8):
        fig.update_layout(height=h, margin=dict(t=top, l=6, r=6, b=6), title=None)
        return fig.to_html(full_html=False, include_plotlyjs=False, default_width="100%", default_height=f"{h}px",
                           config={"displayModeBar": False, "responsive": True})

    def card(title, body, span, sub=""):
        return f'<section class="card s{span}"><h4>{title}<span>{sub}</span></h4>{body}</section>'

    def kpi(l, v, s, cls=""):
        return f'<div class="kpi {cls}"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'

    # 1 cash path with risk band
    f1 = go.Figure()
    f1.add_scatter(x=wk, y=path["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    f1.add_scatter(x=wk, y=path["P10"], line=dict(width=0), fill="tonexty", fillcolor="rgba(11,107,79,.16)", name="80% range")
    f1.add_scatter(x=wk, y=path["Closing"], mode="lines+markers", name="Expected cash", line=dict(color=G, width=3))
    f1.add_scatter(x=wk, y=fc["Closing cash"], mode="lines", name="Invoice-engine path", line=dict(color=GOLD, width=2, dash="dot"))
    f1.add_hline(y=thr, line_dash="dash", line_color=RED, annotation_text="Minimum cash", annotation_font=dict(size=11, color=RED))
    f1.update_layout(legend=dict(orientation="h", y=1.14, font=dict(size=11)))
    # 2 chance of shortage
    pr = path["Chance"].round(0)
    f2 = go.Figure(go.Bar(x=wk, y=pr, marker_color=[RED if v >= 50 else "#d9a400" if v >= 20 else TEAL for v in pr],
                          text=[f"{v:.0f}%" for v in pr], textposition="outside", textfont=dict(size=11)))
    f2.update_yaxes(range=[0, 118], ticksuffix="%")
    # 3 ageing, 4 risk donut, 5 retailers, 6 suppliers
    ag = c["ageing"]
    f3 = go.Figure(go.Bar(x=ag["Days overdue"].astype(str), y=ag["Outstanding"], marker_color=GOLD))
    rk = m["ret_bal"].groupby("Risk")["Outstanding"].sum().reset_index()
    rc = {"High": RED, "Medium": "#d9a400", "Low": TEAL, "n/a (cash only)": "#9aa39d"}
    f4 = go.Figure(go.Pie(labels=rk["Risk"], values=rk["Outstanding"], hole=.58, textinfo="percent", textfont=dict(size=11),
                          marker=dict(colors=[rc.get(x, "#9aa39d") for x in rk["Risk"]])))
    f4.update_layout(legend=dict(orientation="h", y=-0.05, font=dict(size=11)))

    def hbar(df, name, col1, c1, c2):
        d = df.head(6).iloc[::-1]
        f = go.Figure()
        f.add_bar(y=d[name], x=d["Outstanding"], orientation="h", name="Outstanding", marker_color=c1)
        f.add_bar(y=d[name], x=d["Overdue"], orientation="h", name="Overdue", marker_color=c2)
        f.update_layout(barmode="group", legend=dict(orientation="h", y=-0.12, font=dict(size=11)))
        return f
    f5, f6 = hbar(m["ret_bal"], "Retailer", "", G, RED), hbar(m["sup_bal"], "Supplier", "", "#3d5a80", GOLD)
    # 7 model accuracy, 8 weekly net flow
    t = ml["tbl"]
    if len(t):
        f7 = go.Figure(go.Bar(y=t["Model"], x=t["Accuracy %"], orientation="h", text=[f"{v:.0f}%" for v in t["Accuracy %"]],
                              textposition="auto", marker_color=[G if v == ml["best"] else "#9fb3aa" for v in t["Model"]]))
        f7.update_layout(yaxis=dict(autorange="reversed"))
        f7.update_xaxes(range=[0, 100], ticksuffix="%")
        acc_body = fh(f7, 230)
    else:
        acc_body = '<p style="padding:30px 0;color:#6b766f">Not enough history to back-test (needs about 14 weeks).</p>'
    f8 = go.Figure(go.Bar(x=wk, y=path["Net"], marker_color=[TEAL if v >= 0 else RED for v in path["Net"]]))

    # numbers in words
    tot = r["outstanding"]
    hi = m["ret_bal"].loc[m["ret_bal"]["Risk"] == "High", "Outstanding"].sum()
    top3 = m["ret_bal"]["Outstanding"].head(3).sum()
    pc = lambda a, b: 100 * a / b if b else 0.0
    worst = int(path["Chance"].values.argmax())
    ins = "".join(f"<span>{x}</span>" for x in [
        f"<b>{pc(r['overdue'], tot):.0f}%</b> of receivables are overdue ({fm(r['overdue'], cur)})",
        f"High-risk retailers owe <b>{pc(hi, tot):.0f}%</b> of receivables",
        f"Top 3 retailers = <b>{pc(top3, tot):.0f}%</b> of receivables",
        f"Supplier bills overdue: <b>{pc(p['overdue'], p['outstanding']):.0f}%</b>",
        f"Highest chance of cash below minimum: <b>{path['Chance'].max():.0f}%</b> (week {worst + 1})"])
    low_i = int(path["Closing"].values.argmin())
    mx = path["Chance"].max()
    acc = ml["acc"]
    kp = "".join([
        kpi("Opening cash", fm(op, cur), f"Minimum cash {fm(thr, cur)}"),
        kpi("Receivables", fm(r["outstanding"], cur), f"{pc(r['overdue'], tot):.0f}% overdue", "warn" if pc(r["overdue"], tot) >= 30 else ""),
        kpi("Payables", fm(p["outstanding"], cur), f"{pc(p['overdue'], p['outstanding']):.0f}% overdue"),
        kpi("Net position", fm(r["outstanding"] - p["outstanding"], cur), "Receivables minus payables", "bad" if r["outstanding"] < p["outstanding"] else ""),
        kpi("Lowest expected cash", fm(path["Closing"].min(), cur), wk[low_i], "bad" if path["Closing"].min() < thr else ""),
        kpi("Shortage chance (peak)", f"{mx:.0f}%", f"week {worst + 1}" + (" (assumed range)" if ml["assumed"] else ""), "bad" if mx >= 50 else ("warn" if mx >= 20 else "")),
        kpi("Back-tested accuracy", "n/a" if acc is None else f"{acc:.0f}%", "of weekly cash flows"),
        kpi("Macro stress", f"{stress * 100:.0f}%", "inflation + PKR + news", "warn" if stress >= .4 else "")])
    cpi_u = c["cpi_u"]
    fmt = lambda v, u="%": "n/a" if v is None else f"{v:.1f}{u}"
    col = {"Pressure": RED, "Relief": TEAL, "Neutral": "#9aa39d"}
    news = "".join(f'<li><span class="dot" style="background:{col[n["Signal"]]}"></span>{htmllib.escape(n["Headline"])[:105]} '
                   f'<i style="color:#6b766f">({htmllib.escape(n["Source"])})</i></li>' for n in mc["news"][:5]) or "<li>News feeds not reachable right now.</li>"
    mac = (f'<div style="display:flex;gap:14px;flex-wrap:wrap;margin-bottom:6px"><span>Inflation <b>{fmt(cpi_u)}</b></span>'
           f'<span>PKR vs last yr <b>{fmt(mc["dep"])}</b></span><span>GDP <b>{fmt(mc["gdp"])}</b></span>'
           f'<span>USD/PKR <b>{fmt(mc["usd"], "")}</b></span><span>News pressure <b>{mc["neg_share"]:.0f}%</b></span></div><ul class="news">{news}</ul>')
    cards = "".join([
        card("13-week cash outlook", fh(f1, 270, 30), 8, "expected cash with 80% range"),
        card("Chance cash falls below minimum", fh(f2, 270), 4, "by week"),
        card("Receivables ageing", fh(f3, 220), 3, "days overdue"),
        card("Who owes you, by risk", fh(f4, 220), 3, "share of receivables"),
        card("Top retailers", fh(f5, 220), 3),
        card("Suppliers", fh(f6, 220), 3),
        card("Which model is most accurate?", acc_body, 4, "back-test"),
        card("Weekly net cash flow", fh(f8, 230), 4),
        card("Pakistan economy and news", mac, 4, "live signals")])
    pill = '<span class="pill">not back-tested</span>' if acc is None else f'<span class="pill">{acc:.0f}% back-tested accuracy</span>'
    head = (f'<div class="top"><div><h1>{htmllib.escape(c["biz"])} &mdash; Cash Command Centre</h1>'
            f'<small>As of {m["asof"]:%d %b %Y} &middot; 13-week outlook &middot; {cur}</small></div>'
            f'<div>{htmllib.escape(ml["best"])}{pill}</div></div>')
    return (f'<html><head><meta charset="utf-8"><script src="https://cdn.plot.ly/plotly-{PLOTLY_VER}.min.js"></script>'
            f'<style>{DASH_CSS}</style></head><body>{head}<div class="kpis">{kp}</div><div class="ins">{ins}</div>'
            f'<div class="grid">{cards}</div></body></html>')


st.set_page_config(page_title="CashFlow AI - FMCG Distributor Edition", layout="wide")

pio.templates["cf"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color="#0b1220", size=12),
    title=dict(font=dict(size=15, color="#0b1220")), legend=dict(font=dict(size=12)),
    hoverlabel=dict(font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12)),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    xaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    yaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    colorway=["#0b3d2e", "#b8912f", "#2e7d6b", "#b3261e", "#3d5a80", "#6b8f71"]))
pio.templates.default = "cf"
_plotly_chart = st.plotly_chart
def _pc(fig, *a, **k):
    k.setdefault("theme", None)          # keep our own chart styling
    return _plotly_chart(fig, *a, **k)
st.plotly_chart = _pc

# ---- UI DESIGN (styling only; no logic changes)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html { font-size: 14px !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input,
.stApp textarea, .stApp summary, .stApp a, .stApp th, .stApp td, [data-testid="stMarkdownContainer"],
[data-testid="stMetricValue"], [data-testid="stCaptionContainer"], button[data-baseweb="tab"] p { font-family: Inter, Segoe UI, system-ui, sans-serif !important; }
.stApp { background: #f5f3ee; }
.block-container { padding: 1.4rem 2rem 2.5rem 2rem !important; max-width: 1500px; }
header[data-testid="stHeader"] { background: transparent; height: 2.4rem; }
div[data-testid="stVerticalBlock"] { gap: 1rem !important; }
div[data-testid="stHorizontalBlock"] { gap: 1.2rem !important; }
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] { color: #14231c; font-size: 1rem; line-height: 1.55; }
.stApp [data-testid="stCaptionContainer"] * { color: #4b5a52 !important; font-size: .92rem !important; }
.stApp h1 { color: #0b3d2e !important; font-size: 1.6rem !important; font-weight: 800 !important; border-bottom: 3px solid #b8912f;
            padding: 0 0 .5rem 0 !important; margin: 0 0 .8rem 0 !important; }
.stApp h2, .stApp h3 { color: #0b3d2e !important; font-size: 1.2rem !important; font-weight: 700 !important; margin: 1rem 0 .4rem 0 !important; }
section[data-testid="stSidebar"] { background: #0b3d2e; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *, section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * { color: #f5f3ee !important; }
section[data-testid="stSidebar"] h2 { border: none; }
section[data-testid="stSidebar"] input { color: #14231c !important; background: #ffffff !important; font-weight: 600; }
section[data-testid="stSidebar"] hr { border-color: #2c5e4d; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1.2rem 1.3rem !important; }
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: .8rem !important; }
div[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #d9d5c9; background: transparent; flex-wrap: wrap; }
button[data-baseweb="tab"] { background: transparent; padding: 9px 18px !important; height: auto; border-radius: 0; }
.stApp button[data-baseweb="tab"] p { color: #4b5a52 !important; font-weight: 700; font-size: 1rem !important; }
button[data-baseweb="tab"][aria-selected="true"] { border-bottom: 3px solid #b8912f; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #0b3d2e !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }
div[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1rem !important; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #d9d5c9; border-left: 4px solid #0b3d2e; padding: 12px 16px !important; }
.stApp div[data-testid="stMetric"] * { color: #14231c !important; }
.stApp div[data-testid="stMetricLabel"] * { color: #4b5a52 !important; font-weight: 700; text-transform: uppercase; font-size: .75rem !important; white-space: normal !important; }
.stApp div[data-testid="stMetricValue"], .stApp div[data-testid="stMetricValue"] * { font-size: clamp(1.05rem, 1.4vw, 1.4rem) !important; font-weight: 800;
    color: #0b3d2e !important; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
.stApp div[data-testid="stMetricDelta"] * { font-size: .85rem !important; color: #4b5a52 !important; white-space: normal !important; }
.stButton > button, .stDownloadButton > button { background: #0b3d2e; border: 1px solid #0b3d2e; border-radius: 3px; padding: .5rem 1.4rem !important; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { color: #ffffff !important; font-weight: 700; font-size: 1rem !important; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #b8912f; border-color: #b8912f; }
.stApp .stButton > button:hover p, .stApp .stDownloadButton > button:hover p { color: #14231c !important; }
.stButton > button:disabled { background: #cfd6d1; border-color: #cfd6d1; }
section[data-testid="stSidebar"] .stDownloadButton > button { background: #b8912f; border-color: #b8912f; width: 100%; }
.stApp section[data-testid="stSidebar"] .stDownloadButton > button p { color: #14231c !important; }
div[data-testid="stAlert"] { border: 1px solid #d9d5c9; border-radius: 3px; padding: 12px 16px !important; }
div[data-testid="stExpander"] { background: #fff; border: 1px solid #d9d5c9; border-radius: 3px; }
.stApp div[data-testid="stExpander"] summary * { color: #0b3d2e !important; font-weight: 700; font-size: 1rem !important; }
div[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #d9d5c9; padding: 8px; }
div[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1.5px dashed #0b3d2e; border-radius: 3px; padding: 1rem 1.2rem !important; }
.stApp div[data-testid="stFileUploaderDropzone"] * { color: #14231c !important; }
div[data-testid="stChatMessage"] { background: #fff; border: 1px solid #d9d5c9; }
.hero { background: #fff; border: 1px solid #d9d5c9; border-left: 7px solid #b8912f; padding: 14px 20px; margin: 6px 0 14px 0; color: #14231c; }
.callout { display: flex; gap: 14px; padding: 14px 18px; margin: 6px 0 14px 0; border: 1px solid #d9d5c9; border-left-width: 7px; background: #fff; color: #14231c; }
.callout .c-ico { flex: 0 0 34px; height: 34px; border-radius: 50%; background: #14231c; color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 800; }
.callout .c-title { font-size: 1rem; font-weight: 800; text-transform: uppercase; letter-spacing: .6px; margin-bottom: 3px; color: #14231c; }
.callout .c-body { font-size: 1rem; line-height: 1.6; color: #14231c; }
.callout .c-body b { color: #0b3d2e; font-weight: 800; }
.callout.warn { background: #fbf3d9; border-left-color: #b8912f; } .callout.info { background: #e6f2ee; border-left-color: #2e7d6b; }
.callout.danger { background: #fbe5e3; border-left-color: #b3261e; } .callout.ok { background: #e3f3e6; border-left-color: #2e7d32; }
.tbl-wrap { max-height: 380px; overflow: auto; background: #fff; border: 1px solid #d9d5c9; margin: 6px 0 16px 0; }
.tbl-wrap table { border-collapse: collapse; width: 100%; font-family: Inter, Segoe UI, system-ui, sans-serif; font-size: 1rem; color: #14231c; }
.tbl-wrap th { position: sticky; top: 0; background: #0b3d2e; color: #fff; text-align: left; padding: 10px 16px; font-weight: 700; white-space: nowrap; z-index: 1; }
.tbl-wrap td { padding: 8px 16px; border-bottom: 1px solid #e8e4d8; font-variant-numeric: tabular-nums; }
.tbl-wrap tbody tr:nth-child(even) td { background: #f8f6f0; }
.tbl-wrap tbody tr:hover td { background: #f1e8c8; }
.bdg { display: inline-block; padding: 1px 10px; border-radius: 10px; font-weight: 700; border: 1px solid #14231c; white-space: nowrap; }
.b-High, .b-Pressure { background: #f6c9c5; } .b-Medium { background: #f3e1a0; } .b-Low, .b-Relief { background: #c9e8cf; } .b-n, .b-Neutral { background: #e4e7e4; }
::-webkit-scrollbar { width: 10px; height: 10px; } ::-webkit-scrollbar-thumb { background: #9fb3aa; }

/* ---- modern look: rounded cards, soft shadows, pill tabs, tighter headings ---- */
.stApp { background: linear-gradient(180deg, #f7f6f1 0%, #eef2ee 100%); }
.stApp h1 { letter-spacing: -.02em; }
.stApp h2, .stApp h3 { letter-spacing: -.01em; }
div[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[data-testid="stExpander"], div[data-testid="stChatMessage"],
div[data-testid="stAlert"], .callout, .hero, .tbl-wrap, div[data-testid="stFileUploaderDropzone"] {
    border-radius: 14px !important; box-shadow: 0 1px 2px rgba(11,61,46,.05), 0 8px 24px rgba(11,61,46,.06); }
div[data-testid="stMetric"] { border-left-width: 1px !important; border-top: 3px solid #0b3d2e; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; box-shadow: 0 2px 6px rgba(11,61,46,.2); transition: all .15s ease; }
div[data-baseweb="tab-list"] { gap: 6px; border-bottom: none; background: #e9ece6; padding: 5px; border-radius: 999px; width: fit-content; max-width: 100%; }
button[data-baseweb="tab"] { border-radius: 999px !important; padding: 7px 16px !important; }
button[data-baseweb="tab"][aria-selected="true"] { background: #0b3d2e; border-bottom: none; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #ffffff !important; }
.tbl-wrap th { font-size: .82rem; text-transform: uppercase; letter-spacing: .04em; }
.tbl-wrap td { font-size: .95rem; }
.bdg { border-width: 0; padding: 2px 12px; }
.callout .c-ico { border-radius: 10px; }
section[data-testid="stSidebar"] input { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ---- default values for the sidebar widgets
for k, v in {"biz_name": "My Distributor", "currency": "PKR", "opening_cash": 0.0, "min_cash": 0.0,
             "asof": date.today(), "include_new": True, "synthetic": False, "sample": None,
             "chat": [], "insights": "", "confirmed": False, "new_limit": 0.0}.items():
    st.session_state.setdefault(k, v)

# ---- sidebar: workspace
with st.sidebar:
    st.header("Workspace")
    st.text_input("Business name", key="biz_name")
    st.text_input("Currency", key="currency")
    st.number_input("Opening cash balance", key="opening_cash", step=100000.0, format="%.0f")
    st.number_input("Minimum cash threshold", key="min_cash", min_value=0.0, step=100000.0, format="%.0f")
    st.number_input("Credit exposure limit per NEW retailer (0 = auto)", key="new_limit", min_value=0.0, step=100000.0, format="%.0f",
                    help="Retailers with fewer than 3 settled invoices are 'New - estimate only'. An alert is shown when one owes more than this limit. "
                         "0 = use the median outstanding of established retailers.")
    st.date_input("As-of date (opening cash is the balance on this date)", key="asof")
    st.checkbox("Include projected new sales & purchases (run-rate)", key="include_new",
                help="ON: assumes the recent weekly sales and purchases continue. OFF: only existing invoices and bills.")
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

st.title("CashFlow AI - FMCG Distributor Edition")
st.caption("Know when your money will arrive, when your payments are due, and when your business may run short of cash.")
if st.session_state["synthetic"]:
    st.warning("SYNTHETIC DATA: everything shown comes from a fictional demo distributor. "
               "It is NOT real and says nothing about real-world performance.")

def confirm_upload():
    st.session_state["confirmed"] = True


if st.session_state["confirmed"]:
    tab_dash, tab_rec, tab_pay, tab_fc, tab_scn, tab_bt, tab_mac, tab_ai, tab_rep, tab_data = st.tabs(
        ["Dashboard", "Receivables", "Payables", "Forecast", "Scenarios", "Backtest & ML", "Macro & News", "AI Assistant", "Report", "Data"])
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
    st.write("Upload five CSV or Excel (.xlsx) files. Use column names exactly as shown; dates as YYYY-MM-DD.")
    for key, sch in SCHEMAS.items():
        f = st.file_uploader(f"{sch['label']}: {', '.join(sch['cols'])}", type=["csv", "xlsx"], key=f"up_{key}")
        if f is not None:
            try:
                raw = pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)
            except Exception as e:
                msgs.append(("error", f"{sch['label']}: the file could not be read ({e})."))
                continue
            df, mm = clean_table(key, raw)
            msgs += mm
            if df is not None:
                data[key] = df
    msgs += cross_checks(data)
    for level, text in msgs:
        {"error": st.error, "warning": st.warning, "success": st.success}[level](text)
    ready = all(k in data for k in SCHEMAS)
    if not st.session_state["confirmed"]:
        st.button("OK - Build my dashboard", on_click=confirm_upload, disabled=not ready)
        if not ready:
            st.caption(f"{len(data)} of 5 files loaded. The OK button turns on when all five are valid.")

if not st.session_state["confirmed"]:
    st.stop()
if not ready:
    for t in (tab_dash, tab_rec, tab_pay, tab_fc, tab_scn, tab_bt, tab_mac, tab_ai, tab_rep):
        with t:
            st.info("Please upload all five valid files in the Data tab to see results.")
    st.stop()

# ---------------------------------------------------------------- CALCULATE EVERYTHING ONCE
try:
    opening, threshold = float(st.session_state["opening_cash"]), float(st.session_state["min_cash"])
    cur, biz = st.session_state["currency"], st.session_state["biz_name"]
    m = prepare(data, st.session_state["asof"], st.session_state["include_new"])
    fc = run_forecast(m, opening, threshold)
    mc = get_macro()
    stress, cpi_u = macro_stress(mc, float(st.session_state.get("cpi_override", 0.0)))
    infl = (cpi_u or 0.0) / 100 / 4
    SCENARIOS["Live macro stress (CPI, PKR, news)"] = dict(delay_days=int(round(7 * stress)), mult_existing=round(1 - 0.10 * stress, 3),
                                                         mult_supplier=round(1 + infl, 4), mult_opex=round(1 + infl, 4))
    scn, curves = scenario_table(m, opening, threshold)
    ml = ml_engine(data, m, fc, opening, threshold)
    dd = run_daily(m, opening, threshold, ml)
    extra = (f"[Back-test and ML] Best model: {ml['best']}; back-tested accuracy: {'n/a' if ml['acc'] is None else format(ml['acc'], '.0f') + '%'}. Candidate models:\n"
             + csv_text(ml["tbl"]) + "[Chance cash closes below minimum threshold, by week]\n"
             + csv_text(ml["path"][["Week", "Closing", "P10", "P90", "Chance"]])
             + f"[Macro Pakistan] CPI inflation {cpi_u if cpi_u is not None else 'n/a'}% (World Bank or user override); GDP growth {mc['gdp']}%; "
               f"PKR change vs prior year {mc['dep']}%; USD/PKR {mc['usd']}; news pressure share {mc['neg_share']:.0f}%; macro stress score {stress * 100:.0f}%.\n"
             + "[Recent Pakistan headlines]\n" + "\n".join(f"{x['Source']}: {x['Headline']} ({x['Signal']})" for x in mc["news"][:12]))
    extra += "\n[Daily forecast, next 4 weeks (estimate)]\n" + csv_text(dd[["Date", "Closing cash", "Chance %"]])
    items = shortage_items(m, fc)
    assumptions = assumptions_list(m, opening, threshold, cur)
    ageing = (m["inv"][m["inv"]["is_open"]].groupby("bucket", observed=False)["balance"].agg(["sum", "count"])
              .reset_index().rename(columns={"bucket": "Days overdue", "sum": "Outstanding", "count": "Invoices"}))
    ctx = dict(m=m, fc=fc, scn=scn, items=items, assumptions=assumptions, ageing=ageing, opening=opening,
               threshold=threshold, cur=cur, biz=biz, synthetic=st.session_state["synthetic"],
               ml=ml, mc=mc, stress=stress, cpi_u=cpi_u, extra=extra, dd=dd)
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


def shortage_panel(limit=15):
    """Early-warning details for each shortage week."""
    for w, (b, r) in items.items():
        gap = threshold - fc.loc[w, "Closing cash"]
        with st.expander(f"{fc.loc[w, 'Week']}: projected cash {money(fc.loc[w, 'Closing cash'])} "
                         f"({money(gap)} below threshold)", expanded=(w == min(items))):
            c1, c2, c3 = st.columns(3)
            c1.metric("Projected closing cash", money(fc.loc[w, "Closing cash"]))
            c2.metric("Minimum threshold", money(threshold))
            c3.metric("Shortfall", money(gap))
            st.markdown(f"**Supplier bills expected to be paid this week** ({len(b)}, total {money(b['balance'].sum())})")
            show(bill_view(b).head(limit), money=["Bill amount", "Paid so far", "Balance"])
            st.markdown(f"**Retailer invoices expected to be collected this week** ({len(r)}, total {money(r['balance'].sum())})")
            show(inv_view(r).head(limit), money=["Invoice amount", "Paid so far", "Balance"])


# ---------------------------------------------------------------- DASHBOARD
RISKCOL = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#16a34a", "n/a (cash only)": "#64748b"}


def style(fig, h=340, title=None):
    fig.update_layout(height=h, margin=dict(t=46 if title else 12, l=12, r=12, b=10),
                      title=dict(text=title, font=dict(size=14, color="#0b1220")) if title else None,
                      legend=dict(orientation="h", y=-0.18))
    return fig


with tab_dash:
    components.html(dash_html(ctx), height=1240, scrolling=True)
    with st.expander("AI summary for the owner (Groq)"):
        if st.button("Generate AI insights"):
            key = get_api_key()
            if not key:
                st.warning("Add your Groq API key in the sidebar (or in Streamlit secrets) first.")
            else:
                with st.spinner("Writing summary..."):
                    st.session_state["insights"] = ask_groq(
                        SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx),
                        [{"role": "user", "content": "Write a short summary for the business owner using percentages: (1) cash position, (2) shortage chance and why, "
                                                     "(3) retailers to follow up, (4) supplier payments to watch, (5) macro risks from the news and inflation. Max 180 words."}], key)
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
        fig = go.Figure(go.Bar(x=ageing["Days overdue"], y=ageing["Outstanding"], marker_color="#1f3b73"))
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, key="rec_ageing_chart")
    st.markdown("**Retailer-wise balances**")
    show(m["ret_bal"], money=["Invoiced", "Paid", "Outstanding", "Overdue"])

    # new retailers (no history): flag + exposure alert
    new_r = m["beh"].loc[m["beh"]["History basis"].str.startswith("New"), "Retailer"].tolist()
    if new_r:
        rb = m["ret_bal"]
        est = rb.loc[~rb["Retailer"].isin(new_r), "Outstanding"]
        lim = float(st.session_state["new_limit"]) or (float(est.median()) if len(est) else 0.0)
        hot = rb[rb["Retailer"].isin(new_r) & (rb["Outstanding"] > lim)]
        if len(hot):
            names = "; ".join(f"{htmllib.escape(x.Retailer)} ({money(x.Outstanding)})" for x in hot.itertuples())
            callout("danger", "New retailer exposure alert",
                    f"{len(hot)} new retailer(s) without payment history owe more than the limit of <b>{money(lim)}</b>: {names}. "
                    f"Their collection date is only an estimate (portfolio 75th-percentile delay). Consider limiting further credit until they have paid {MIN_HISTORY} invoices.")
        else:
            callout("info", "New retailers - estimate only",
                    f"{len(new_r)} retailer(s) have fewer than {MIN_HISTORY} settled invoices and use the conservative portfolio delay: "
                    f"{', '.join(htmllib.escape(x) for x in new_r)}. None is above the exposure limit of <b>{money(lim)}</b>.")

    st.subheader("Retailer payment behaviour")
    with st.expander("How collection risk is decided (rules)", expanded=True):
        st.markdown(
            f"- **High**: average delay >= {HIGH_DELAY} days, OR late-payment rate >= {HIGH_LATE:.0%}.\n"
            f"- **Medium**: average delay >= {MED_DELAY} days, OR late-payment rate >= {MED_LATE:.0%}, OR the recent trend is *Worsening*.\n"
            f"- **Low**: everything else.\n"
            f"- **Limited history** (fewer than {MIN_HISTORY} settled credit invoices): *Medium* by default, *High* if an invoice is more than 30 days overdue. "
            f"The conservative portfolio 75th-percentile delay ({m['port_p75']:.0f} days) is used instead and the retailer is flagged 'New - estimate only'. "
            f"After {MIN_HISTORY} settled invoices the retailer switches to its own history automatically.\n"
            f"- Delay = payment date - due date. Late-payment rate counts settled late invoices plus open overdue invoices. "
            f"Trend compares the last 3 settled invoices with earlier ones (change of {TREND_DAYS}+ days). Cash sales are excluded.")
    show(m["beh"].drop(columns=["_exp_delay", "_p25", "_p75"]), pct=["Late-payment rate"], dec1=["Avg days to pay", "Median days to pay", "Avg delay (days)"])
    st.markdown("**Open invoices with expected collection date**")
    show(inv_view(m["open_inv"].sort_values("expected_date")), money=["Invoice amount", "Paid so far", "Balance"])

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
    st.markdown("**Weekly expected supplier payments**")
    wk = fc[["Week", "Open-bill payments", "New-purchase payments"]].copy()
    wk["Total"] = wk["Open-bill payments"] + wk["New-purchase payments"]
    show(wk, money=["Open-bill payments", "New-purchase payments", "Total"])
    fig = go.Figure(go.Bar(x=wk["Week"], y=wk["Total"], marker_color="#d9534f"))
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig, key="pay_weekly_chart")

# ---------------------------------------------------------------- FORECAST
with tab_fc:
    st.subheader("13-week cash-flow forecast")
    callout("warn", "Forecast notice", DISCLAIMER)
    money_cols = [c for c in fc.columns if c not in ("Week", "Week start", "Week end", "Shortage?")]
    show(fc, money=money_cols)
    ok = bool(np.allclose(fc["Opening cash"] + fc["Total inflows"] - fc["Total outflows"], fc["Closing cash"]))
    st.caption("Check: opening cash + inflows - outflows = closing cash for every week: " + ("passed." if ok else "FAILED."))
    st.plotly_chart(forecast_chart(fc, threshold, path=ml["path"]), key="fc_forecast_chart")
    beyond = m["open_inv"][m["open_inv"]["week"] >= HORIZON_WEEKS]["balance"].sum()
    if beyond > 0:
        st.caption(f"{money(beyond)} of open invoices are expected to be collected after week 13 and are not in the forecast.")

    st.subheader(f"Next {DAILY_DAYS // 7} weeks: day by day (estimate)")
    hit = dd[dd["Shortage?"]]
    if len(hit):
        h0 = hit.iloc[0]
        callout("danger", "First projected shortage day",
                f"Cash is expected to fall below the minimum on <b>{h0['Date']:%a %d %b %Y}</b>: projected <b>{money(h0['Closing cash'])}</b> "
                f"({money(threshold - h0['Closing cash'])} below the threshold). Chance of a shortage that day: <b>{h0['Chance %']:.0f}%</b>.")
    else:
        pk = dd.loc[dd["Chance %"].idxmax()]
        callout("ok", "No shortage day expected in the next 4 weeks",
                f"Highest chance of falling below the minimum: <b>{pk['Chance %']:.0f}%</b> on {pk['Date']:%a %d %b %Y}.")
    st.plotly_chart(daily_chart(dd, threshold), key="fc_daily_chart")
    st.caption(DAILY_NOTE)
    show(dd.drop(columns=["Shortage?"]), money=["Opening cash", "Inflows", "Outflows", "Closing cash", "P10", "P90"], dec1=["Chance %"])

    st.subheader("Shortage early warning")
    if items:
        shortage_panel()
    else:
        st.success("No shortage weeks under the base case.")
    with st.expander("Assumptions used in this forecast", expanded=True):
        for a in assumptions:
            st.markdown(f"- {a}")

# ---------------------------------------------------------------- SCENARIOS
with tab_scn:
    st.subheader("What-if scenarios")
    callout("warn", "Forecast notice", "Each scenario changes only the stated item; everything else stays as in the base case. " + DISCLAIMER)
    show(scn, money=["Lowest closing cash", "Closing cash W13", "Largest shortfall"])
    fig = go.Figure()
    for name, f in curves.items():
        fig.add_trace(go.Scatter(x=f["Week"], y=f["Closing cash"], mode="lines+markers", name=name))
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=threshold, y1=threshold,
                  line=dict(color="#b45309", dash="dash"))
    fig.update_layout(title="Closing cash by scenario", height=440, legend=dict(orientation="h", y=-0.35))
    st.plotly_chart(fig, key="scn_curves_chart")
    if not st.session_state["include_new"]:
        st.info("'Sales collections reduced 15%' has no effect while run-rate new sales are switched off in the sidebar.")

# ---------------------------------------------------------------- BACKTEST & ML
with tab_bt:
    st.subheader("Back-test and ML model")
    callout("info", "How this works", "The app re-runs each model at past dates (as if it were standing there), compares its forecast with the cash that "
            "really moved, and keeps the <b>most accurate</b> one for the future. Accuracy = 100% minus the average error on weekly inflows and outflows.")
    k = st.columns(3)
    k[0].metric("Best model", ml["best"])
    k[1].metric("Back-tested accuracy", "n/a" if ml["acc"] is None else f"{ml['acc']:.0f}%")
    k[2].metric("Risk range basis", "Assumed 15% (too little history)" if ml["assumed"] else "Measured from past forecast errors")
    st.subheader("Models compared")
    show(ml["tbl"], dec1=["Accuracy %", "Inflow error %", "Outflow error %"])
    st.subheader("Chance of cash closing below the minimum, week by week")
    show(ml["path"].rename(columns={"Chance": "Chance below minimum %"}), money=["Net", "Closing", "P10", "P90"], dec1=["Chance below minimum %"])
    if len(ml["detail"]):
        st.subheader("Raw back-test (invoice engine vs what really happened)")
        d = ml["detail"].rename(columns={"pred_in": "Forecast inflow", "act_in": "Actual inflow", "pred_out": "Forecast outflow", "act_out": "Actual outflow"})
        show(d, money=["Forecast inflow", "Actual inflow", "Forecast outflow", "Actual outflow"])

# ---------------------------------------------------------------- MACRO & NEWS
with tab_mac:
    st.subheader("Pakistan economy and news signals")
    k = st.columns(5)
    k[0].metric("Inflation (CPI)", "n/a" if cpi_u is None else f"{cpi_u:.1f}%", mc["cpi_yr"] or None, delta_color="off")
    k[1].metric("GDP growth", "n/a" if mc["gdp"] is None else f"{mc['gdp']:.1f}%", mc["gdp_yr"] or None, delta_color="off")
    k[2].metric("PKR vs last year", "n/a" if mc["dep"] is None else f"{mc['dep']:.1f}%")
    k[3].metric("USD / PKR", "n/a" if mc["usd"] is None else f"{mc['usd']:,.1f}")
    k[4].metric("News pressure", f"{mc['neg_share']:.0f}%")
    callout("warn", "Live macro stress scenario", f"Stress score <b>{stress * 100:.0f}%</b> (40% inflation, 30% PKR weakness, 30% news). It is added to the Scenarios tab as: "
            f"retailers pay <b>{int(round(7 * stress))} days</b> later, collections <b>{10 * stress:.0f}%</b> lower, supplier and expense costs <b>{infl * 100:.1f}%</b> higher "
            f"(inflation spread over 13 weeks). This is a transparent rule of thumb, not an official forecast.")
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
    q = st.chat_input("Ask a question about your cash position, retailers, suppliers or scenarios")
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
    st.write("Sheets: Summary, Forecast, Daily 4 weeks, Shortage Alerts, Receivables, Retailer Balances, Payment Behaviour, "
             "Payables, Supplier Balances, Scenarios, Assumptions, Backtest, Cash chance by week, Macro news.")
    if st.session_state["synthetic"]:
        st.warning("The report will be based on SYNTHETIC data. Do not present it as real performance.")
    st.download_button("Download Excel report", data=report_bytes,
                       file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
