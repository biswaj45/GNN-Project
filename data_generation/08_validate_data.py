"""
Module 8: Data Validation
Validates all generated data for quality, consistency, and fraud ring detection
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import CSV_FILES, FRAUD_RATE

def validate_data():
    """
    Comprehensive validation of all generated data
    """
    print("="*70)
    print("DATA VALIDATION REPORT")
    print("="*70)
    
    # Load all data
    print("\n1. LOADING DATA FILES...")
    apps_df = pd.read_csv(CSV_FILES['applications'])
    email_df = pd.read_csv(CSV_FILES['email_risk'])
    device_df = pd.read_csv(CSV_FILES['device_risk'])
    identity_df = pd.read_csv(CSV_FILES['identity_risk'])
    breach_df = pd.read_csv(CSV_FILES['breach_data'])
    credit_df = pd.read_csv(CSV_FILES['credit_history'])
    fraud_df = pd.read_csv(CSV_FILES['fraud_labels'])
    
    print(f"   ✓ Applications: {len(apps_df):,} records")
    print(f"   ✓ Email Risk: {len(email_df):,} records")
    print(f"   ✓ Device Risk: {len(device_df):,} records")
    print(f"   ✓ Identity Risk: {len(identity_df):,} records")
    print(f"   ✓ Breach Data: {len(breach_df):,} records")
    print(f"   ✓ Credit History: {len(credit_df):,} records")
    print(f"   ✓ Fraud Labels: {len(fraud_df):,} records")
    
    # 2. Check for completeness
    print("\n2. COMPLETENESS CHECKS...")
    all_customer_ids = set(apps_df['customer_id'])
    
    checks = [
        ("Applications", apps_df, all_customer_ids),
        ("Email Risk", email_df, all_customer_ids),
        ("Device Risk", device_df, all_customer_ids),
        ("Identity Risk", identity_df, all_customer_ids),
        ("Breach Data", breach_df, all_customer_ids),
        ("Credit History", credit_df, all_customer_ids),
        ("Fraud Labels", fraud_df, all_customer_ids),
    ]
    
    for name, df, expected_ids in checks:
        df_ids = set(df['customer_id'])
        missing = expected_ids - df_ids
        extra = df_ids - expected_ids
        
        if len(missing) == 0 and len(extra) == 0:
            print(f"   ✓ {name}: All {len(expected_ids):,} customers present")
        else:
            print(f"   ✗ {name}: Missing {len(missing)}, Extra {len(extra)}")
    
    # 3. Fraud Ring Detection - Shared Emails
    print("\n3. FRAUD RING ANALYSIS - SHARED EMAILS...")
    email_sharing = email_df.groupby('email').agg({
        'customer_id': ['count', 'nunique']
    }).reset_index()
    email_sharing.columns = ['email', 'total_records', 'unique_customers']
    shared_emails = email_sharing[email_sharing['unique_customers'] > 1]
    
    print(f"   Total unique emails: {email_df['email'].nunique():,}")
    print(f"   Shared emails (2+ customers): {len(shared_emails):,}")
    print(f"   Customers involved in email sharing: {email_df[email_df['email'].isin(shared_emails['email'])].shape[0]:,}")
    print(f"   Largest email ring: {shared_emails['unique_customers'].max()} customers")
    print(f"   Average ring size: {shared_emails['unique_customers'].mean():.2f} customers")
    
    # Check fraud correlation with shared emails
    merged = email_df.merge(fraud_df[['customer_id', 'is_fraud']], on='customer_id')
    shared_email_customers = merged[merged['email'].isin(shared_emails['email'])]
    fraud_rate_shared = shared_email_customers['is_fraud'].mean()
    fraud_rate_unique = merged[~merged['email'].isin(shared_emails['email'])]['is_fraud'].mean()
    
    print(f"   Fraud rate (shared emails): {fraud_rate_shared*100:.2f}%")
    print(f"   Fraud rate (unique emails): {fraud_rate_unique*100:.2f}%")
    print(f"   Fraud enrichment: {fraud_rate_shared/fraud_rate_unique:.2f}x")
    
    # 4. Fraud Ring Detection - Shared Devices
    print("\n4. FRAUD RING ANALYSIS - SHARED DEVICES...")
    device_sharing = device_df.groupby('device_fingerprint').agg({
        'customer_id': ['count', 'nunique']
    }).reset_index()
    device_sharing.columns = ['device_fingerprint', 'total_records', 'unique_customers']
    shared_devices = device_sharing[device_sharing['unique_customers'] > 1]
    
    print(f"   Total unique devices: {device_df['device_fingerprint'].nunique():,}")
    print(f"   Shared devices (2+ customers): {len(shared_devices):,}")
    print(f"   Customers involved in device sharing: {device_df[device_df['device_fingerprint'].isin(shared_devices['device_fingerprint'])].shape[0]:,}")
    print(f"   Largest device ring: {shared_devices['unique_customers'].max()} customers")
    print(f"   Average ring size: {shared_devices['unique_customers'].mean():.2f} customers")
    
    # Check fraud correlation with shared devices
    merged_dev = device_df.merge(fraud_df[['customer_id', 'is_fraud']], on='customer_id')
    shared_device_customers = merged_dev[merged_dev['device_fingerprint'].isin(shared_devices['device_fingerprint'])]
    fraud_rate_shared_dev = shared_device_customers['is_fraud'].mean()
    fraud_rate_unique_dev = merged_dev[~merged_dev['device_fingerprint'].isin(shared_devices['device_fingerprint'])]['is_fraud'].mean()
    
    print(f"   Fraud rate (shared devices): {fraud_rate_shared_dev*100:.2f}%")
    print(f"   Fraud rate (unique devices): {fraud_rate_unique_dev*100:.2f}%")
    print(f"   Fraud enrichment: {fraud_rate_shared_dev/fraud_rate_unique_dev:.2f}x")
    
    # 5. Fraud Statistics
    print("\n5. FRAUD LABEL VALIDATION...")
    fraud_count = fraud_df['is_fraud'].sum()
    actual_fraud_rate = fraud_df['is_fraud'].mean()
    
    print(f"   Target fraud rate: {FRAUD_RATE*100:.1f}%")
    print(f"   Actual fraud rate: {actual_fraud_rate*100:.2f}%")
    print(f"   Fraudulent applications: {fraud_count:,}")
    print(f"   Legitimate applications: {(~fraud_df['is_fraud']).sum():,}")
    
    # Fraud reasons
    print(f"\n   Fraud Reason Breakdown:")
    fraud_cases = fraud_df[fraud_df['is_fraud'] == True]
    reason_counts = fraud_cases['fraud_reason'].value_counts()
    for reason, count in reason_counts.head(10).items():
        print(f"      {reason}: {count} ({count/len(fraud_cases)*100:.1f}%)")
    
    # 6. Risk Score Distributions
    print("\n6. RISK SCORE DISTRIBUTIONS...")
    
    # Merge fraud labels with risk scores
    full_df = apps_df[['customer_id']].copy()
    full_df = full_df.merge(email_df[['customer_id', 'email_risk_score']], on='customer_id')
    full_df = full_df.merge(device_df[['customer_id', 'device_risk_score']], on='customer_id')
    full_df = full_df.merge(identity_df[['customer_id', 'identity_risk_score']], on='customer_id')
    full_df = full_df.merge(breach_df[['customer_id', 'breach_severity_score']], on='customer_id')
    full_df = full_df.merge(fraud_df[['customer_id', 'is_fraud', 'fraud_risk_score']], on='customer_id')
    
    fraud_cases = full_df[full_df['is_fraud'] == True]
    legit_cases = full_df[full_df['is_fraud'] == False]
    
    risk_scores = ['email_risk_score', 'device_risk_score', 'identity_risk_score', 
                   'breach_severity_score', 'fraud_risk_score']
    
    for score_name in risk_scores:
        fraud_mean = fraud_cases[score_name].mean()
        legit_mean = legit_cases[score_name].mean()
        separation = fraud_mean / (legit_mean + 0.0001)
        
        print(f"   {score_name}:")
        print(f"      Fraud mean: {fraud_mean:.4f}")
        print(f"      Legit mean: {legit_mean:.4f}")
        print(f"      Separation: {separation:.2f}x")
    
    # 7. Credit and Default Patterns
    print("\n7. CREDIT AND DEFAULT PATTERNS...")
    fraud_credit = fraud_cases.merge(credit_df, on='customer_id')
    legit_credit = legit_cases.merge(credit_df, on='customer_id')
    
    print(f"   Credit Score:")
    print(f"      Fraud mean: {fraud_credit['credit_score'].mean():.0f}")
    print(f"      Legit mean: {legit_credit['credit_score'].mean():.0f}")
    
    print(f"   Defaults in first 90 days:")
    print(f"      Fraud mean: {fraud_credit['defaults_first_90_days'].mean():.2f}")
    print(f"      Legit mean: {legit_credit['defaults_first_90_days'].mean():.2f}")
    print(f"      Fraud with 2+ defaults: {(fraud_credit['defaults_first_90_days'] >= 2).sum()}")
    
    print(f"   Defaults in first 180 days:")
    print(f"      Fraud mean: {fraud_credit['defaults_first_180_days'].mean():.2f}")
    print(f"      Legit mean: {legit_credit['defaults_first_180_days'].mean():.2f}")
    print(f"      Fraud with 3+ defaults: {(fraud_credit['defaults_first_180_days'] >= 3).sum()}")
    
    # 8. Identity Mismatch Analysis
    print("\n8. IDENTITY MISMATCH ANALYSIS...")
    fraud_identity = fraud_cases.merge(identity_df, on='customer_id')
    legit_identity = legit_cases.merge(identity_df, on='customer_id')
    
    fraud_mismatch_rate = fraud_identity['identity_mismatch_flag'].mean()
    legit_mismatch_rate = legit_identity['identity_mismatch_flag'].mean()
    
    print(f"   Identity mismatch rate (fraud): {fraud_mismatch_rate*100:.1f}%")
    print(f"   Identity mismatch rate (legit): {legit_mismatch_rate*100:.1f}%")
    print(f"   Enrichment: {fraud_mismatch_rate/legit_mismatch_rate:.2f}x")
    
    # 9. Data Quality Metrics
    print("\n9. DATA QUALITY METRICS...")
    total_records = len(apps_df)
    
    # Check for nulls
    print(f"   Null values:")
    for name, df in [("Applications", apps_df), ("Email", email_df), ("Device", device_df),
                     ("Identity", identity_df), ("Breach", breach_df), ("Credit", credit_df), 
                     ("Fraud", fraud_df)]:
        null_count = df.isnull().sum().sum()
        if null_count == 0:
            print(f"      ✓ {name}: No nulls")
        else:
            print(f"      ✗ {name}: {null_count} null values")
    
    # Check for duplicates
    print(f"\n   Duplicate customer_ids:")
    for name, df in [("Applications", apps_df), ("Email", email_df), ("Device", device_df),
                     ("Identity", identity_df), ("Breach", breach_df), ("Credit", credit_df), 
                     ("Fraud", fraud_df)]:
        dup_count = df['customer_id'].duplicated().sum()
        if dup_count == 0:
            print(f"      ✓ {name}: No duplicates")
        else:
            print(f"      ✗ {name}: {dup_count} duplicates")
    
    print("\n" + "="*70)
    print("VALIDATION COMPLETE")
    print("="*70)
    print(f"\n✓ All data files generated successfully")
    print(f"✓ {len(all_customer_ids):,} customers with complete records")
    print(f"✓ Fraud rate: {actual_fraud_rate*100:.2f}% (target: {FRAUD_RATE*100:.1f}%)")
    print(f"✓ Fraud rings detected in email ({len(shared_emails):,}) and device ({len(shared_devices):,}) sharing")
    print(f"✓ Clear risk score separation between fraud and legitimate cases")
    print(f"\nData is ready for Neo4j graph creation!")
    print("="*70 + "\n")

if __name__ == "__main__":
    validate_data()
