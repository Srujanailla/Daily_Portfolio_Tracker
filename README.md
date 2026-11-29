# Portfolio rules tracker

Scores every holding against a list of yes/no technical rules after each US close and publishes a dashboard:
clear buy/sell signals on top, the full rules matrix below, then a report per stock.

## Setup (once)
1. Push this folder to a new GitHub repo.
2. Repo **Settings > Pages > Build and deployment > Source: GitHub Actions**.
3. **Actions > Daily signals > Run workflow** for the first run. After that it runs every weekday at 22:30 UTC.

## Everyday changes
- Holdings: edit `portfolio.yaml` (Yahoo Finance symbols).
- Rules and thresholds: edit `rules.yaml`. Set `enabled: false` to switch a rule off, add `weight: 2` to count it double,
  or override a number for one ticker under `overrides`.
- Pushing either file rebuilds the dashboard.

## Run locally
    pip install -r requirements.txt
    python -m tracker.build            # live prices
    python -m tracker.build --sample   # synthetic prices, no network
    python -m unittest discover -s tests
    cd site && python -m http.server   # open http://localhost:8000

Rule types available: see `RULE_TYPES` in `tracker/rules.py`. Not financial advice.
