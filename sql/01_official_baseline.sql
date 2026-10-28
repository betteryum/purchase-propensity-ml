-- Phase 1: Official BigQuery ML baseline reproduction
--
-- Official source:
-- https://cloud.google.com/bigquery/docs/create-machine-learning-model
--
-- Important:
-- Reproduce the official tutorial deliberately.
-- Do not paste SQL without understanding each selected field.
--
-- Questions to answer:
-- 1. What does one row represent?
-- 2. What is the label?
-- 3. When is every feature available?
-- 4. How are training and evaluation periods defined?
-- 5. Does the setup match a future-purchase marketing use case?


-- ============================================================
-- 1. DATA AUDIT
-- ============================================================

-- TODO:
-- Inspect date coverage, row grain, identifiers, transactions,
-- missing values, and repeated fields.


-- ============================================================
-- 2. TRAINING DATA
-- ============================================================

-- TODO:
-- Add the official training-data query.
-- For every selected field, add a short comment explaining:
-- - its meaning
-- - why it is included
-- - when it becomes available


-- ============================================================
-- 3. MODEL CREATION
-- ============================================================

-- TODO:
-- Add the official CREATE MODEL statement.
-- Document every model option.


-- ============================================================
-- 4. MODEL EVALUATION
-- ============================================================

-- TODO:
-- Add the official evaluation query.
-- Record the result in docs/phases/phase-1-baseline.md.


-- ============================================================
-- 5. PREDICTION INSPECTION
-- ============================================================

-- TODO:
-- Inspect representative predictions.
-- Do not treat example predictions as sufficient evaluation.


-- ============================================================
-- 6. LEAKAGE AUDIT
-- ============================================================

-- TODO:
-- Create a query or table showing each model field and its
-- prediction-time availability.