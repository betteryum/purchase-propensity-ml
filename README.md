# Purchase Propensity ML

Leakage-safe purchase propensity modeling from Google Analytics
session data using BigQuery, Python, scikit-learn, and MLflow.

## Business Problem

Predict whether a user will purchase during a future label window
using only browsing behavior available before the prediction cutoff.

The resulting scores could be used to rank users for marketing outreach.

## Project Goals

- Build a reproducible training dataset with BigQuery SQL
- Prevent prediction-time data leakage
- Compare models through controlled experiments
- Evaluate ranking quality and probability calibration
- Implement a production-style batch scoring workflow

## Tech Stack

- SQL and BigQuery
- Python
- pandas
- scikit-learn
- LightGBM or XGBoost
- MLflow
- pytest
- GitHub Actions

## Current Status

Phase 1 — Problem Definition and Official Baseline

See [ROADMAP.md](ROADMAP.md) for the project plan.

## Project Structure

Project structure will be expanded as each phase is completed.

## Data

This project uses the public Google Analytics sample ecommerce dataset
available through BigQuery.

Raw data and credentials are not committed to this repository.
