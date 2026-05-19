# Channel Attribution Model — D2C Analytics

## The business problem
A D2C pet/wellness brand spending ₹50K/month across
Google Ads, Instagram, and Influencer had no visibility
into which channel actually drove sales or which
customers came back.

## What I built
- SQL schema (PostgreSQL) — sessions, events, orders, ad spend
- Python attribution model — first-touch, last-touch, linear
- Cohort LTV analysis by acquisition channel
- Power BI dashboard with scenario modelling

## Key insight
> Influencer channel shows the lowest CTR but the highest
> 90-day LTV (₹2,800 vs ₹1,100 for Google Ads). Shifting
> 20% of Google budget to Influencer generates ~₹3.1L
> additional revenue over 6 months at the same total spend.

## Tech stack
SQL · Python · Pandas · Matplotlib · Power BI

## How to run
1. Run `d2c-attribution.sql` in PostgreSQL
2. Run `attribution_model.py`
3. Import the `powerbi_*.csv` files into Power BI
