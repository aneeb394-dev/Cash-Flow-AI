"""
CashFlow AI – FMCG Distributor Edition  (hackathon MVP, single file)

Know when your money will arrive, when your payments are due,
and when your business may run short of cash.

HOW THE FILE IS ORGANISED
  1. Constants & settings          (change the Groq model name here)
  2. Data validation               (clean_table, cross_checks)
  3. Calculation functions         (deterministic: Pandas/NumPy only, NO AI)
  4. Forecast & scenarios          (13-week cash flow)
  5. Synthetic sample data
  6. AI helpers (Groq)             (the AI only explains numbers calculated above)
  7. Excel report
  8. Streamlit user interface
"""
import html as htmllib
import io
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

# =====================================================================
# 1. CONSTANTS & SETTINGS
# =====================================================================
GROQ_MODEL = "openai/gpt-oss-120b"   # <- if Groq renames the model, change it here only

HORIZON_WEEKS = 13          # forecast length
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


def behaviour(inv, asof):
    """Retailer payment behaviour (credit invoices only). Returns (table, portfolio_median_delay, portfolio_median_days)."""
    credit = inv[~inv["is_cash"]]
    done_all = credit[credit["settled_date"].notna()]
    port_delay = float((done_all["settled_date"] - done_all["due_date"]).dt.days.median()) if len(done_all) else 0.0
    port_days = float((done_all["settled_date"] - done_all["doc_date"]).dt.days.median()) if len(done_all) else 30.0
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
                     "History basis": "Limited - portfolio default used" if limited else "Own history",
                     "Risk": risk,
                     "_exp_delay": port_delay if limited else float(dly.median())})
    cols = ["Retailer", "Settled credit invoices", "Avg days to pay", "Median days to pay", "Avg delay (days)",
            "Late-payment rate", "Recent trend", "History basis", "Risk", "_exp_delay"]
    return pd.DataFrame(rows, columns=cols), port_delay, port_days


def expected_receipts(inv, beh, port_delay, asof):
    """Expected collection date for every open invoice."""
    o = inv[inv["is_open"]].copy()
    bmap = beh.set_index("Retailer")
    o["risk"] = o["party"].map(bmap["Risk"]).fillna("Medium")
    o["exp_delay"] = o["party"].map(bmap["_exp_delay"]).fillna(port_delay)
    o["exp_delay"] = pd.to_numeric(o["exp_delay"], errors="coerce").fillna(port_delay).astype(float)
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
    sup_bal = balances(bills, "Supplier", "Billed").rename(columns={"Billed total": "Billed"})

    def totals(df):
        out = float(df["balance"].sum())
        over = float(df.loc[df["days_overdue"] > 0, "balance"].sum())
        return dict(total=float(df["amount"].sum()), paid=float(df["paid"].sum()), overpaid=float(df["overpaid"].sum()),
                    outstanding=out, overdue=over, current=out - over)

    return dict(asof=asof, inv=inv, bills=bills, beh=beh, open_inv=open_inv, open_bills=ob,
                rec=totals(inv), pay=totals(bills), ret_bal=ret_bal, sup_bal=sup_bal,
                port_delay=port_delay, port_days=port_days, sup_delay=sup_delay, sup_days=sup_days,
                weekly_sales=weekly_sales, n_sales_weeks=n_s, cash_share=cash_share,
                weekly_bills=weekly_bills, opex_tbl=opex_tbl, opex_week=float(opex_tbl["Weekly average"].sum()),
                n_opex_weeks=n_e, include_new=include_new, ignored=ignored)


# =====================================================================
# 4. 13-WEEK FORECAST, SHORTAGES, SCENARIOS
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

    opex = m["opex_week"] * s["mult_opex"]
    rows, cash = [], float(opening)
    for w in range(W):
        start = asof + pd.Timedelta(days=7 * w)
        infl = ex_in[w] + new_in[w]
        outf = ex_out[w] + new_out[w] + opex
        close = cash + infl - outf
        rows.append({"Week": f"W{w + 1} ({start:%d %b})", "Week start": start, "Week end": start + pd.Timedelta(days=6),
                     "Opening cash": cash, "Existing collections": ex_in[w], "New-sales collections": new_in[w],
                     "Total inflows": infl, "Open-bill payments": ex_out[w], "New-purchase payments": new_out[w],
                     "Operating expenses": opex, "Total outflows": outf, "Closing cash": close,
                     "Shortage?": bool(close < threshold)})
        cash = close
    return pd.DataFrame(rows)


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
        f"Retailers with fewer than {MIN_HISTORY} settled credit invoices use the portfolio median delay ({m['port_delay']:.0f} days).",
        "If that date has already passed, collection is assumed within "
        f"{OVERDUE_CATCHUP_DAYS['Low']}/{OVERDUE_CATCHUP_DAYS['Medium']}/{OVERDUE_CATCHUP_DAYS['High']} days of the as-of date for Low/Medium/High-risk retailers.",
        "Cash sales (due date = invoice date) are excluded from retailer behaviour statistics. Statistics use settled invoices (plus open overdue ones for the late-payment rate), "
        "so they may understate delays of slow payers.",
        f"Existing payables: each open bill balance is paid on: due date + the business's own median payment delay ({m['sup_delay']:.0f} days); "
        f"overdue bills are assumed paid {SUPPLIER_CATCHUP_DAYS} days after the as-of date. Payments are NOT automated.",
        f"Operating expenses: average weekly amount per category over the last {m['n_opex_weeks']:.0f} weeks = {cur} {m['opex_week']:,.0f} per week, repeated every week.",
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
          DISCLAIMER]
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
         "[Retailer balances and risk]\n" + csv_text(m["ret_bal"][["Retailer", "Outstanding", "Overdue", "Risk"]], 25),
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
        sheets = {"Summary": summary, "Forecast": tidy(fc), "Shortage Alerts": alerts,
                  "Receivables": tidy(inv_view(m["open_inv"])), "Retailer Balances": m["ret_bal"],
                  "Payment Behaviour": m["beh"].drop(columns=["_exp_delay"]), "Payables": tidy(bill_view(m["open_bills"])),
                  "Supplier Balances": m["sup_bal"], "Scenarios": c["scn"],
                  "Assumptions": pd.DataFrame({"Assumption": c["assumptions"]})}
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
    """Shows a table with readable number and date formats (large Arial HTML table)."""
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


def forecast_chart(fc, threshold, title="13-week cash forecast"):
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
    fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=thr, y1=thr,
                  line=dict(color="#b45309", dash="dash"))
    fig.add_annotation(xref="paper", yref="y", x=1, y=thr, text="Minimum cash threshold",
                       showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#b45309", size=12))
    fig.update_layout(title=title, barmode="relative", height=380, legend=dict(orientation="h", y=-0.2))
    return fig


st.set_page_config(page_title="CashFlow AI - FMCG Distributor Edition", layout="wide")

pio.templates["cf"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Arial, Helvetica, sans-serif", color="#0b1220", size=12),
    title=dict(font=dict(size=15, color="#0b1220")), legend=dict(font=dict(size=12)),
    hoverlabel=dict(font=dict(family="Arial, Helvetica, sans-serif", size=12)),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    xaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    yaxis=dict(gridcolor="#e2e8f0", linecolor="#0b1220", automargin=True, tickfont=dict(color="#0b1220", size=11)),
    colorway=["#0b1220", "#f59e0b", "#0f766e", "#dc2626", "#6366f1", "#16a34a"]))
pio.templates.default = "cf"
_plotly_chart = st.plotly_chart
def _pc(fig, *a, **k):
    k.setdefault("theme", None)          # keep our own chart styling
    return _plotly_chart(fig, *a, **k)
st.plotly_chart = _pc

# ---- UI DESIGN (styling only; no logic changes)
st.markdown("""
<style>
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button,
.stApp input, .stApp textarea, .stApp summary, .stApp a, .stApp table, .stApp th, .stApp td,
[data-testid="stMarkdownContainer"], [data-testid="stMetricValue"], [data-testid="stCaptionContainer"],
button[data-baseweb="tab"] p { font-family: Arial, Helvetica, sans-serif !important; }
.stApp { background: #e9edf3; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1450px; }
header[data-testid="stHeader"] { background: transparent; }
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] { color: #0b1220; }
.stApp [data-testid="stCaptionContainer"] * { color: #1e293b !important; }

/* title bar */
.stApp h1 { background: #0b1220; border-left: 12px solid #f59e0b; padding: 1rem 1.4rem !important; margin-bottom: .4rem !important;
            font-size: 2rem !important; font-weight: 800 !important; box-shadow: 6px 6px 0 rgba(11,18,32,.2); }
.stApp h1, .stApp h1 * { color: #ffffff !important; }
.stApp h2, .stApp h3 { color: #0b1220 !important; font-weight: 800 !important; border-left: 7px solid #f59e0b; padding-left: 12px; }
.hero { background: #ffffff; border: 2px solid #0b1220; border-left: 12px solid #f59e0b; padding: 14px 18px; margin: 8px 0 14px 0;
        font-size: 1.05rem; color: #0b1220; box-shadow: 6px 6px 0 rgba(11,18,32,.2); }

/* sidebar */
section[data-testid="stSidebar"] { background: #0b1220; border-right: 4px solid #f59e0b; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *, section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #f8fafc !important; }
section[data-testid="stSidebar"] h2 { border-left: 7px solid #f59e0b; padding-left: 10px; }
section[data-testid="stSidebar"] input { color: #0b1220 !important; background: #ffffff !important; font-weight: 600; }
section[data-testid="stSidebar"] hr { border-color: #334155; }

/* tabs */
div[data-baseweb="tab-list"] { gap: 6px; background: #0b1220; padding: 8px; flex-wrap: wrap; box-shadow: 6px 6px 0 rgba(11,18,32,.2); }
button[data-baseweb="tab"] { background: transparent; padding: 10px 20px; height: auto; border-radius: 0; }
.stApp button[data-baseweb="tab"] p { color: #e2e8f0 !important; font-weight: 700; font-size: .95rem; }
button[data-baseweb="tab"]:hover { background: #1e293b; }
button[data-baseweb="tab"][aria-selected="true"] { background: #f59e0b; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: #0b1220 !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }

/* KPI tiles */
div[data-testid="stMetric"] { background: #0b1220; border-top: 6px solid #f59e0b; padding: 16px 18px; border-radius: 2px;
                              box-shadow: 5px 5px 0 rgba(11,18,32,.25); }
div[data-testid="stHorizontalBlock"] > div:nth-child(1) div[data-testid="stMetric"] { border-top-color: #f59e0b; }
div[data-testid="stHorizontalBlock"] > div:nth-child(2) div[data-testid="stMetric"] { border-top-color: #2dd4bf; }
div[data-testid="stHorizontalBlock"] > div:nth-child(3) div[data-testid="stMetric"] { border-top-color: #fb7185; }
div[data-testid="stHorizontalBlock"] > div:nth-child(4) div[data-testid="stMetric"] { border-top-color: #a5b4fc; }
div[data-testid="stHorizontalBlock"] > div:nth-child(5) div[data-testid="stMetric"] { border-top-color: #4ade80; }
.stApp div[data-testid="stMetric"] * { color: #ffffff !important; }
.stApp div[data-testid="stMetricLabel"] * { color: #fde68a !important; font-weight: 700; text-transform: uppercase; font-size: .74rem; letter-spacing: .5px; }
.stApp div[data-testid="stMetricValue"] * { font-weight: 800; font-size: 1.65rem; }
.stApp div[data-testid="stMetricDelta"] * { color: #fcd34d !important; font-weight: 700; }

/* buttons */
.stButton > button, .stDownloadButton > button { background: #f59e0b; border: 2px solid #0b1220; border-radius: 2px; padding: .6rem 1.4rem;
                                                 box-shadow: 4px 4px 0 #0b1220; transition: all .15s ease; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { color: #0b1220 !important; font-weight: 800; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #fbbf24; transform: translate(-2px,-2px); box-shadow: 6px 6px 0 #0b1220; border-color: #0b1220; }
.stButton > button:disabled { background: #cbd5e1; box-shadow: none; opacity: .9; }
section[data-testid="stSidebar"] .stDownloadButton > button { border-color: #f59e0b; box-shadow: 4px 4px 0 #f59e0b; width: 100%; }

/* panels */
div[data-testid="stAlert"] { border: 2px solid #0b1220; border-radius: 2px; }
div[data-testid="stExpander"] { background: #ffffff; border: 2px solid #0b1220; border-radius: 2px; box-shadow: 5px 5px 0 rgba(11,18,32,.15); }
.stApp div[data-testid="stExpander"] summary * { color: #0b1220 !important; font-weight: 700; }
div[data-testid="stDataFrame"] { border: 2px solid #0b1220; border-radius: 2px; box-shadow: 5px 5px 0 rgba(11,18,32,.15); }
div[data-testid="stPlotlyChart"] { background: #ffffff; border: 2px solid #0b1220; border-radius: 2px; padding: 8px; box-shadow: 5px 5px 0 rgba(11,18,32,.15); }
div[data-testid="stFileUploaderDropzone"] { background: #ffffff; border: 2px dashed #0b1220; border-radius: 2px; }
.stApp div[data-testid="stFileUploaderDropzone"] * { color: #0b1220 !important; }
div[data-testid="stChatMessage"] { background: #ffffff; border: 2px solid #0b1220; border-radius: 2px; }

html { font-size: 17px !important; }
.stApp p, .stApp li, .stApp label { font-size: 1rem; line-height: 1.55; }
.stApp label p, .stApp [data-testid="stWidgetLabel"] p { font-weight: 700; font-size: 1rem; }
.stApp [data-testid="stCaptionContainer"] * { font-size: .95rem !important; }
.stApp h2 { font-size: 1.7rem !important; }
.stApp h3 { font-size: 1.45rem !important; }
.stApp button[data-baseweb="tab"] p { font-size: 1.05rem !important; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { font-size: 1.05rem !important; }
.stApp div[data-testid="stExpander"] summary * { font-size: 1.05rem !important; }
.stApp input { font-size: 1rem !important; }
div[data-testid="stAlert"] { padding: 14px 18px; }
.stApp div[data-testid="stAlert"] p { font-size: 1.08rem; font-weight: 700; }

/* KPI tiles: never cut off values */
div[data-testid="stMetric"] { min-height: 132px; }
.stApp div[data-testid="stMetricValue"], .stApp div[data-testid="stMetricValue"] * {
    font-size: clamp(1.25rem, 1.7vw, 1.75rem) !important; font-weight: 800; white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere; line-height: 1.2; }
.stApp div[data-testid="stMetricLabel"] *, .stApp div[data-testid="stMetricLabel"] { white-space: normal !important; font-size: .85rem !important; }
.stApp div[data-testid="stMetricDelta"], .stApp div[data-testid="stMetricDelta"] * { font-size: .95rem !important; white-space: normal !important; }

/* callouts */
.callout { display: flex; gap: 18px; align-items: flex-start; padding: 18px 22px; margin: 12px 0 18px 0; color: #0b1220;
           border: 2px solid #0b1220; box-shadow: 6px 6px 0 #0b1220; font-family: Arial, Helvetica, sans-serif; }
.callout .c-ico { flex: 0 0 48px; height: 48px; background: #0b1220; color: #ffffff; font-size: 1.7rem; font-weight: 900;
                  display: flex; align-items: center; justify-content: center; }
.callout .c-title { font-size: 1.2rem; font-weight: 900; text-transform: uppercase; letter-spacing: .8px; margin-bottom: 6px; color: #0b1220; }
.callout .c-body { font-size: 1.12rem; line-height: 1.6; font-weight: 600; color: #0b1220; }
.callout .c-body b { background: #0b1220; color: #ffffff; padding: 1px 8px; font-weight: 800; white-space: nowrap; }
.callout.warn { background: #fff1b8; border-left: 16px solid #f59e0b; }
.callout.info { background: #d4f4ee; border-left: 16px solid #0f766e; }
.callout.danger { background: #ffd9d9; border-left: 16px solid #dc2626; }
.callout.ok { background: #d6f5df; border-left: 16px solid #16a34a; }

/* tables */
.tbl-wrap { max-height: 560px; overflow: auto; background: #ffffff; border: 2px solid #0b1220; box-shadow: 5px 5px 0 rgba(11,18,32,.18); margin: 8px 0 18px 0; }
.tbl-wrap table { border-collapse: collapse; width: 100%; font-family: Arial, Helvetica, sans-serif; font-size: 1rem; color: #0b1220; }
.tbl-wrap th { position: sticky; top: 0; background: #0b1220; color: #ffffff; text-align: left; padding: 12px 14px; font-weight: 800; white-space: nowrap; z-index: 1; }
.tbl-wrap td { padding: 10px 14px; border-bottom: 1px solid #cbd5e1; white-space: nowrap; font-weight: 500; font-variant-numeric: tabular-nums; }
.tbl-wrap tbody tr:nth-child(even) td { background: #f1f5f9; }
.tbl-wrap tbody tr:hover td { background: #fde68a; }
.bdg { display: inline-block; padding: 2px 12px; font-weight: 800; border: 2px solid #0b1220; }
.b-High { background: #fecaca; } .b-Medium { background: #fde68a; } .b-Low { background: #bbf7d0; } .b-n { background: #e2e8f0; }

/* ---- COMPACT LAYOUT: same font sizes, tighter spacing ---- */
.block-container { padding: .5rem 1.1rem .8rem 1.1rem !important; max-width: 100% !important; }
header[data-testid="stHeader"] { height: 1.6rem; min-height: 0; }
div[data-testid="stVerticalBlock"] { gap: .4rem !important; }
div[data-testid="stHorizontalBlock"] { gap: .6rem !important; }
.stApp h1 { padding: .4rem 1rem !important; margin: 0 0 .1rem 0 !important; border-left-width: 10px; box-shadow: 4px 4px 0 rgba(11,18,32,.2); }
.stApp h2, .stApp h3 { padding-top: 0 !important; padding-bottom: 0 !important; margin: .2rem 0 0 0 !important; }
div[data-testid="stHeading"] { padding: 0 !important; margin: 0 !important; }
.stApp [data-testid="stMarkdownContainer"] p { margin: 0 0 .2rem 0; }
.stApp [data-testid="stCaptionContainer"] { margin: 0; padding: 0; }
.stApp hr { margin: .4rem 0 !important; }
div[data-testid="stMetric"] { min-height: 0 !important; padding: 7px 12px !important; border-top-width: 5px; box-shadow: 3px 3px 0 rgba(11,18,32,.25); }
div[data-baseweb="tab-list"] { padding: 4px; gap: 4px; box-shadow: 3px 3px 0 rgba(11,18,32,.2); }
button[data-baseweb="tab"] { padding: 6px 16px !important; }
div[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: .4rem !important; }
.callout { padding: 8px 14px; margin: 2px 0 6px 0; gap: 12px; box-shadow: 4px 4px 0 #0b1220; border-left-width: 10px !important; }
.callout .c-ico { flex: 0 0 38px; height: 38px; font-size: 1.4rem; }
.callout .c-title { margin-bottom: 1px; }
.callout .c-body { line-height: 1.4; }
.hero { padding: 8px 14px; margin: 2px 0 6px 0; box-shadow: 4px 4px 0 rgba(11,18,32,.2); }
.tbl-wrap { max-height: 300px; margin: 2px 0 6px 0; box-shadow: 3px 3px 0 rgba(11,18,32,.18); }
.tbl-wrap th { padding: 6px 12px; }
.tbl-wrap td { padding: 4px 12px; }
.bdg { padding: 0 10px; }
div[data-testid="stAlert"] { padding: 6px 12px !important; }
div[data-testid="stPlotlyChart"] { padding: 2px; box-shadow: 3px 3px 0 rgba(11,18,32,.15); }
div[data-testid="stExpander"] { box-shadow: 3px 3px 0 rgba(11,18,32,.15); }
div[data-testid="stExpander"] details > div { padding: .3rem .8rem !important; }
div[data-testid="stFileUploaderDropzone"] { padding: .4rem .8rem !important; }
.stButton > button, .stDownloadButton > button { padding: .3rem 1.1rem !important; box-shadow: 3px 3px 0 #0b1220; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: .5rem 1rem !important; }
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: .3rem !important; }

/* ---- AIRY + SMALL FONT LAYOUT ---- */
html { font-size: 13px !important; }
.block-container { padding: 1.4rem 2rem 2.5rem 2rem !important; }
header[data-testid="stHeader"] { height: 2.4rem; }
div[data-testid="stVerticalBlock"] { gap: 1rem !important; }
div[data-testid="stHorizontalBlock"] { gap: 1.2rem !important; }
.stApp h1 { font-size: 1.6rem !important; padding: .8rem 1.3rem !important; margin: 0 0 .8rem 0 !important; }
.stApp h2 { font-size: 1.35rem !important; margin: 1rem 0 .4rem 0 !important; }
.stApp h3 { font-size: 1.2rem !important; margin: 1rem 0 .4rem 0 !important; }
.stApp [data-testid="stMarkdownContainer"] p { margin: 0 0 .5rem 0; }
.stApp hr { margin: 1rem 0 !important; }
div[data-testid="stMetric"] { padding: 14px 18px !important; min-height: 100px !important; }
.stApp div[data-testid="stMetricValue"], .stApp div[data-testid="stMetricValue"] * { font-size: clamp(1.05rem, 1.4vw, 1.45rem) !important; }
.stApp div[data-testid="stMetricLabel"] *, .stApp div[data-testid="stMetricLabel"] { font-size: .78rem !important; }
.stApp div[data-testid="stMetricDelta"], .stApp div[data-testid="stMetricDelta"] * { font-size: .85rem !important; }
div[data-baseweb="tab-list"] { padding: 6px; gap: 6px; }
button[data-baseweb="tab"] { padding: 9px 22px !important; }
.stApp button[data-baseweb="tab"] p { font-size: 1rem !important; }
div[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1rem !important; }
.callout { padding: 14px 20px; margin: 6px 0 14px 0; gap: 16px; }
.callout .c-ico { flex: 0 0 40px; height: 40px; font-size: 1.3rem; }
.callout .c-title { font-size: 1rem; margin-bottom: 4px; }
.callout .c-body { font-size: 1rem; line-height: 1.6; }
.hero { padding: 14px 20px; margin: 6px 0 14px 0; font-size: 1rem; }
.tbl-wrap { max-height: 380px; margin: 6px 0 16px 0; }
.tbl-wrap th { padding: 10px 16px; }
.tbl-wrap td { padding: 8px 16px; }
div[data-testid="stAlert"] { padding: 12px 16px !important; }
.stApp div[data-testid="stAlert"] p { font-size: 1rem; }
div[data-testid="stPlotlyChart"] { padding: 10px; }
div[data-testid="stExpander"] details > div { padding: .8rem 1.2rem !important; }
div[data-testid="stFileUploaderDropzone"] { padding: 1rem 1.2rem !important; }
.stButton > button, .stDownloadButton > button { padding: .5rem 1.5rem !important; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { font-size: 1rem !important; }
.stApp div[data-testid="stExpander"] summary * { font-size: 1rem !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1.2rem 1.3rem !important; }
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: .8rem !important; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #0b1220; }
</style>
""", unsafe_allow_html=True)

# ---- default values for the sidebar widgets
for k, v in {"biz_name": "My Distributor", "currency": "PKR", "opening_cash": 0.0, "min_cash": 0.0,
             "asof": date.today(), "include_new": True, "synthetic": False, "sample": None,
             "chat": [], "insights": "", "confirmed": False}.items():
    st.session_state.setdefault(k, v)

# ---- sidebar: workspace
with st.sidebar:
    st.header("Workspace")
    st.text_input("Business name", key="biz_name")
    st.text_input("Currency", key="currency")
    st.number_input("Opening cash balance", key="opening_cash", step=100000.0, format="%.0f")
    st.number_input("Minimum cash threshold", key="min_cash", min_value=0.0, step=100000.0, format="%.0f")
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
    tab_dash, tab_rec, tab_pay, tab_fc, tab_scn, tab_ai, tab_rep, tab_data = st.tabs(
        ["Dashboard", "Receivables", "Payables", "Forecast", "Scenarios", "AI Assistant", "Report", "Data"])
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
    for t in (tab_dash, tab_rec, tab_pay, tab_fc, tab_scn, tab_ai, tab_rep):
        with t:
            st.info("Please upload all five valid files in the Data tab to see results.")
    st.stop()

# ---------------------------------------------------------------- CALCULATE EVERYTHING ONCE
try:
    opening, threshold = float(st.session_state["opening_cash"]), float(st.session_state["min_cash"])
    cur, biz = st.session_state["currency"], st.session_state["biz_name"]
    m = prepare(data, st.session_state["asof"], st.session_state["include_new"])
    fc = run_forecast(m, opening, threshold)
    scn, curves = scenario_table(m, opening, threshold)
    items = shortage_items(m, fc)
    assumptions = assumptions_list(m, opening, threshold, cur)
    ageing = (m["inv"][m["inv"]["is_open"]].groupby("bucket", observed=False)["balance"].agg(["sum", "count"])
              .reset_index().rename(columns={"bucket": "Days overdue", "sum": "Outstanding", "count": "Invoices"}))
    ctx = dict(m=m, fc=fc, scn=scn, items=items, assumptions=assumptions, ageing=ageing, opening=opening,
               threshold=threshold, cur=cur, biz=biz, synthetic=st.session_state["synthetic"])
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
    callout("warn", "Forecast notice", DISCLAIMER)
    if n_short:
        callout("danger", "Cash shortage warning",
                f"<b>{n_short} of 13</b> weeks are projected below the minimum threshold of <b>{money(threshold)}</b>. "
                f"Lowest point: <b>{money(fc.loc[low_i, 'Closing cash'])}</b> in <b>{fc.loc[low_i, 'Week']}</b>.")
    else:
        callout("ok", "Cash position healthy", "No week is projected below the minimum cash threshold (under the stated assumptions).")
    rc, pc = m["rec"], m["pay"]
    k = st.columns(5)
    k[0].metric("Opening cash", money(opening))
    k[1].metric("Receivables outstanding", money(rc["outstanding"]), f"{money(rc['overdue'])} overdue", delta_color="off")
    k[2].metric("Payables outstanding", money(pc["outstanding"]), f"{money(pc['overdue'])} overdue", delta_color="off")
    k[3].metric("Lowest projected cash", money(fc.loc[low_i, "Closing cash"]), fc.loc[low_i, "Week"], delta_color="off")
    k[4].metric("Weeks below threshold", n_short)
    k2 = st.columns(5)
    k2[0].metric("Net position (AR - AP)", money(rc["outstanding"] - pc["outstanding"]))
    k2[1].metric("Overdue receivables", f"{(rc['overdue'] / rc['outstanding'] if rc['outstanding'] else 0):.0%}")
    k2[2].metric("High-risk retailers", int((m["beh"]["Risk"] == "High").sum()))
    k2[3].metric("Typical days to collect", f"{m['port_days']:.0f}")
    k2[4].metric("Weekly sales run-rate", money(m["weekly_sales"]))

    g1, g2 = st.columns([2, 1])
    with g1:
        st.plotly_chart(forecast_chart(fc, threshold).update_layout(height=330, margin=dict(t=44, l=8, r=8, b=6)),
                        key="dash_forecast_chart")
    with g2:
        rk = m["ret_bal"].groupby("Risk")["Outstanding"].sum().reset_index()
        f2 = go.Figure(go.Pie(labels=rk["Risk"], values=rk["Outstanding"], hole=.55, textinfo="percent", textposition="outside",
                              textfont=dict(size=12, color="#0b1220"),
                              marker=dict(colors=[RISKCOL.get(x, "#64748b") for x in rk["Risk"]])))
        st.plotly_chart(style(f2, 330, "Outstanding by collection risk"), key="dash_risk")

    h1, h2, h3 = st.columns(3)
    with h1:
        f1 = go.Figure(go.Bar(x=ageing["Days overdue"].astype(str), y=ageing["Outstanding"], marker_color="#f59e0b"))
        st.plotly_chart(style(f1, 300, "Receivables ageing"), key="dash_ageing")
    with h2:
        t6 = m["ret_bal"].head(6).iloc[::-1]
        f3 = go.Figure()
        f3.add_bar(y=t6["Retailer"], x=t6["Outstanding"], orientation="h", name="Outstanding", marker_color="#0f766e")
        f3.add_bar(y=t6["Retailer"], x=t6["Overdue"], orientation="h", name="Overdue", marker_color="#dc2626")
        f3.update_layout(barmode="group")
        st.plotly_chart(style(f3, 300, "Top retailers"), key="dash_ret")
    with h3:
        s6 = m["sup_bal"].head(6).iloc[::-1]
        f4 = go.Figure()
        f4.add_bar(y=s6["Supplier"], x=s6["Outstanding"], orientation="h", name="Outstanding", marker_color="#0b1220")
        f4.add_bar(y=s6["Supplier"], x=s6["Overdue"], orientation="h", name="Overdue", marker_color="#f59e0b")
        f4.update_layout(barmode="group")
        st.plotly_chart(style(f4, 300, "Suppliers"), key="dash_sup")

    i1, i2 = st.columns(2)
    with i1:
        net = (fc["Total inflows"] - fc["Total outflows"]).tolist()
        f5 = go.Figure(go.Bar(x=fc["Week"].astype(str), y=net, marker_color=["#16a34a" if v >= 0 else "#dc2626" for v in net]))
        f5.update_xaxes(tickangle=-40)
        st.plotly_chart(style(f5, 330, "Weekly net cash flow"), key="dash_net")
    with i2:
        lo_v = scn["Lowest closing cash"].tolist()
        f6 = go.Figure(go.Bar(y=scn["Scenario"], x=lo_v, orientation="h",
                              marker_color=["#dc2626" if v < threshold else "#0f766e" for v in lo_v]))
        f6.add_vline(x=threshold, line_dash="dash", line_color="#b45309")
        f6.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(style(f6, 330, "Lowest cash by scenario (red = below threshold)"), key="dash_scn")

    col_t, col_a = st.columns([3, 2])
    with col_t:
        st.subheader("Retailers to follow up (largest overdue balances)")
        top = m["ret_bal"].sort_values("Overdue", ascending=False).head(5)
        show(top[["Retailer", "Outstanding", "Overdue", "Risk"]], money=["Outstanding", "Overdue"])
    with col_a:
        st.subheader("AI insights")
        if st.button("Generate AI insights"):
            key = get_api_key()
            if not key:
                st.warning("Add your Groq API key in the sidebar (or in Streamlit secrets) first.")
            else:
                with st.spinner("Writing summary..."):
                    st.session_state["insights"] = ask_groq(
                        SYSTEM_PROMPT + "\n\nCONTEXT:\n" + build_context(ctx),
                        [{"role": "user", "content": "Write a short summary for the business owner: (1) cash position, (2) the main shortage risk and why, "
                                                     "(3) which retailers to follow up, (4) supplier payments to watch, (5) the most damaging scenario. Max 180 words."}], key)
        if st.session_state["insights"]:
            st.markdown(st.session_state["insights"])
            st.caption("AI text explains the calculated numbers only. It was generated from the figures at the time of the click.")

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

    st.subheader("Retailer payment behaviour")
    with st.expander("How collection risk is decided (rules)", expanded=True):
        st.markdown(
            f"- **High**: average delay >= {HIGH_DELAY} days, OR late-payment rate >= {HIGH_LATE:.0%}.\n"
            f"- **Medium**: average delay >= {MED_DELAY} days, OR late-payment rate >= {MED_LATE:.0%}, OR the recent trend is *Worsening*.\n"
            f"- **Low**: everything else.\n"
            f"- **Limited history** (fewer than {MIN_HISTORY} settled credit invoices): *Medium* by default, *High* if an invoice is more than 30 days overdue. "
            f"The portfolio median delay ({m['port_delay']:.0f} days) is used instead of the retailer's own.\n"
            f"- Delay = payment date - due date. Late-payment rate counts settled late invoices plus open overdue invoices. "
            f"Trend compares the last 3 settled invoices with earlier ones (change of {TREND_DAYS}+ days). Cash sales are excluded.")
    show(m["beh"].drop(columns=["_exp_delay"]), pct=["Late-payment rate"], dec1=["Avg days to pay", "Median days to pay", "Avg delay (days)"])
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
    st.plotly_chart(forecast_chart(fc, threshold), key="fc_forecast_chart")
    beyond = m["open_inv"][m["open_inv"]["week"] >= HORIZON_WEEKS]["balance"].sum()
    if beyond > 0:
        st.caption(f"{money(beyond)} of open invoices are expected to be collected after week 13 and are not in the forecast.")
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
    st.write("Sheets: Summary, Forecast, Shortage Alerts, Receivables, Retailer Balances, Payment Behaviour, "
             "Payables, Supplier Balances, Scenarios, Assumptions.")
    if st.session_state["synthetic"]:
        st.warning("The report will be based on SYNTHETIC data. Do not present it as real performance.")
    st.download_button("Download Excel report", data=report_bytes,
                       file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
