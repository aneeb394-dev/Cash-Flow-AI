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
    st.download_button("Download Excel report", data=report_bytes,
                       file_name="cashflow_ai_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
