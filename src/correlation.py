# File: src/correlation.py
# Run this script:
# python src/correlation.py

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path


def main():
    """
    Load sentiment timeline and incident log.
    Run lag correlation analysis and t-tests.
    """
    
    # Load the daily sentiment aggregation
    daily_file = Path("data/processed/daily_sentiment.csv")
    if not daily_file.exists():
        print("ERROR: daily_sentiment.csv not found.")
        print("Please run sentiment.py first.")
        return
    
    daily = pd.read_csv(daily_file)
    daily['date_day'] = pd.to_datetime(daily['date_day'])
    
    # ─── Create incident log ────────────────────────────────
    # In production: load this from your operations team or monitoring system.
    # For now: enter manually from known events.
    
    incidents = pd.DataFrame({
    'date': pd.to_datetime([
        '2026-06-12',  # The Facebook outage from 5-4 days ago
    ]),
    'type': [
        'Major Outage'
    ],
    'severity': [5],
    'duration_hours': [4.0]  # Adjust based on how long it lasted
    })
    
    print(f"Incident log ({len(incidents)} events):")
    print(incidents.to_string(index=False))
    
    # ─── Mark incident windows in daily data ────────────────
    # Incident day + 2 days after (complaint lag window)
    
    daily['incident'] = 0
    daily['severity'] = 0
    
    for _, inc in incidents.iterrows():
        mask = ((daily['date_day'] >= inc['date']) &
                (daily['date_day'] <= inc['date'] + pd.Timedelta(days=2)))
        daily.loc[mask, 'incident'] = 1
        daily.loc[mask, 'severity'] = inc['severity']
    
    # ─── Smoothed sentiment ─────────────────────────────────
    # 7-day rolling average removes daily noise
    
    daily = daily.sort_values('date_day')
    daily['sentiment_7d'] = (
        daily['avg_sentiment']
        .rolling(7, min_periods=3, center=True)
        .mean()
    )
    
    # ─── Lag correlation analysis ───────────────────────────
    
    print(f"\n" + "─" * 65)
    print(f"LAG CORRELATION ANALYSIS: Incidents → Sentiment")
    print(f"─" * 65)
    print(f"{'Lag':>8}  {'Correlation':>14}  {'p-value':>10}  {'Result'}")
    print(f"─" * 65)
    
    best_lag = 0
    best_corr = 0
    
    for lag in range(0, 5):
        shifted = daily['incident'].shift(lag)
        valid = daily['avg_sentiment'].notna() & shifted.notna()
        
        if valid.sum() < 10:
            continue
        
        corr, pval = stats.pearsonr(
            daily.loc[valid, 'avg_sentiment'],
            shifted[valid]
        )
        
        significance = "★ SIGNIFICANT" if pval < 0.05 else ""
        print(f"  {lag} day(s)    {corr:+.4f}          {pval:.4f}    {significance}")
        
        # Track strongest correlation
        if abs(corr) > abs(best_corr):
            best_corr = corr
            best_lag = lag
    
    print(f"\nStrongest correlation: {best_corr:+.4f} at {best_lag} day lag")
    
    # ─── T-test: incident windows vs baseline ───────────────
    
    inc_sent = daily[daily['incident'] == 1]['avg_sentiment']
    base_sent = daily[daily['incident'] == 0]['avg_sentiment']
    
    t_stat, p_val = stats.ttest_ind(inc_sent, base_sent)
    
    print(f"\n" + "─" * 65)
    print(f"T-TEST: Incident Windows vs Baseline")
    print(f"─" * 65)
    print(f"  Mean sentiment during incidents : {inc_sent.mean():+.4f}")
    print(f"  Mean sentiment at baseline      : {base_sent.mean():+.4f}")
    print(f"  Difference                      : {inc_sent.mean()-base_sent.mean():+.4f}")
    print(f"\n  T-statistic  : {t_stat:.4f}")
    print(f"  p-value      : {p_val:.4f}")
    
    if p_val < 0.05:
        print(f"  Result       : STATISTICALLY SIGNIFICANT ★")
        print(f"               (p < 0.05: less than 5% chance this happened by random)")
    else:
        print(f"  Result       : Not statistically significant")
    
    # ─── Save results ──────────────────────────────────────
    
    daily.to_csv("data/processed/daily_with_incidents.csv", index=False)
    incidents.to_csv("data/incidents/incident_log.csv", index=False)
    
    print(f"\n✓ Saved: data/processed/daily_with_incidents.csv")
    print(f"✓ Saved: data/incidents/incident_log.csv")


if __name__ == "__main__":
    main()