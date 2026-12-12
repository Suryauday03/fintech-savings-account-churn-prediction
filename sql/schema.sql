-- FinTech Savings Account Churn Prediction
-- MySQL 8.4 schema
-- Run CREATE DATABASE first, then select/use fintech_churn_db.

CREATE DATABASE IF NOT EXISTS fintech_churn_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_0900_ai_ci;

USE fintech_churn_db;

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(30) NOT NULL,
    age SMALLINT NULL,
    region VARCHAR(50) NULL,
    employment_type VARCHAR(60) NULL,
    annual_income_inr DECIMAL(16,2) NULL,
    account_tenure_months SMALLINT NULL,
    app_plan VARCHAR(30) NULL,
    risk_segment VARCHAR(30) NULL,
    monthly_transactions INT NULL,
    monthly_spend_inr DECIMAL(16,2) NULL,
    average_balance_inr DECIMAL(16,2) NULL,
    failed_payments_6m SMALLINT NULL,
    support_tickets_6m SMALLINT NULL,
    days_since_last_login INT NULL,
    has_savings_goal TINYINT NULL,
    auto_save_enabled TINYINT NULL,
    churn_90d TINYINT NOT NULL,
    PRIMARY KEY (customer_id),
    INDEX idx_customers_churn_90d (churn_90d),
    INDEX idx_customers_region (region),
    INDEX idx_customers_app_plan (app_plan),
    CONSTRAINT chk_customers_churn_90d CHECK (churn_90d IN (0, 1)),
    CONSTRAINT chk_customers_savings_goal CHECK (has_savings_goal IS NULL OR has_savings_goal IN (0, 1)),
    CONSTRAINT chk_customers_auto_save CHECK (auto_save_enabled IS NULL OR auto_save_enabled IN (0, 1))
) ENGINE=InnoDB;
