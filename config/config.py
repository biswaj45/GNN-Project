"""
Configuration management for GNN Fraud Detection System
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Neo4j Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "frauddetection123")

# Data Generation Parameters
NUM_APPLICATIONS = int(os.getenv("NUM_APPLICATIONS", 10000))
FRAUD_RATE = float(os.getenv("FRAUD_RATE", 0.015))

# Risk thresholds for fraud patterns
EARLY_DEFAULT_DAYS_90 = 90
EARLY_DEFAULT_DAYS_180 = 180
DEFAULT_THRESHOLD_90 = 2  # 2+ defaults in 90 days = fraud
DEFAULT_THRESHOLD_180 = 3  # 3+ defaults in 180 days = fraud

# Model Configuration
HIDDEN_CHANNELS = int(os.getenv("HIDDEN_CHANNELS", 64))
NUM_LAYERS = int(os.getenv("NUM_LAYERS", 3))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", 0.001))
EPOCHS = int(os.getenv("EPOCHS", 100))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 256))

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
TRAIN_VAL_TEST_SPLIT = (TRAIN_RATIO, VAL_RATIO, TEST_RATIO)

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

# CSV file paths
CSV_FILES = {
    "applications": DATA_DIR / "01_applications.csv",
    "email_risk": DATA_DIR / "02_email_risk.csv",
    "device_risk": DATA_DIR / "03_device_risk.csv",
    "identity_risk": DATA_DIR / "04_identity_risk.csv",
    "breach_data": DATA_DIR / "05_breach_data.csv",
    "credit_history": DATA_DIR / "06_credit_history.csv",
    "fraud_labels": DATA_DIR / "07_fraud_labels.csv",
}

# Feature columns for each data source
FEATURE_COLUMNS = {
    "email": ["email_risk_score", "email_age_days", "domain_reputation_score"],
    "device": ["device_risk_score", "device_age_days", "device_trust_score"],
    "identity": ["identity_risk_score", "ssn_match_score", "address_verification_score", "phone_verification_score"],
    "breach": ["breach_severity_score", "days_since_breach", "breach_count"],
    "credit": ["credit_score", "payment_history_score", "utilization_ratio", "total_defaults"],
    "application": ["application_amount", "income", "employment_length_years"]
}
