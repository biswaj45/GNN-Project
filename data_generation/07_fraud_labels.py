"""
Module 7: Generate Fraud Labels
Combines all risk signals to generate final fraud labels
Based on:
1. Early defaults: 2+ defaults in first 90 days
2. Severe defaults: 3+ defaults in first 180 days
3. Identity mismatches
Target: ~1.5% fraud rate
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import CSV_FILES, FRAUD_RATE, DEFAULT_THRESHOLD_90, DEFAULT_THRESHOLD_180

np.random.seed(42)

def generate_fraud_labels():
    """
    Generate fraud labels by combining multiple risk signals
    
    Returns:
        DataFrame with fraud labels and contributing factors
    """
    print("Generating fraud labels...")
    print(f"Target fraud rate: {FRAUD_RATE*100}%")
    
    # Load all data sources
    print("Loading data sources...")
    apps_df = pd.read_csv(CSV_FILES['applications'])
    email_df = pd.read_csv(CSV_FILES['email_risk'])
    device_df = pd.read_csv(CSV_FILES['device_risk'])
    identity_df = pd.read_csv(CSV_FILES['identity_risk'])
    breach_df = pd.read_csv(CSV_FILES['breach_data'])
    credit_df = pd.read_csv(CSV_FILES['credit_history'])
    
    # Merge all data
    df = apps_df[['customer_id', 'application_date']].copy()
    df = df.merge(email_df[['customer_id', 'email', 'email_risk_score']], on='customer_id')
    df = df.merge(device_df[['customer_id', 'device_fingerprint', 'device_risk_score']], on='customer_id')
    df = df.merge(identity_df[['customer_id', 'identity_risk_score', 'identity_mismatch_flag', 
                                'credit_inquiries_90d']], on='customer_id')
    df = df.merge(breach_df[['customer_id', 'breach_severity_score', 'has_breach']], on='customer_id')
    df = df.merge(credit_df[['customer_id', 'credit_score', 'defaults_first_90_days', 
                              'defaults_first_180_days', 'total_defaults']], on='customer_id')
    
    # Fraud determination logic
    fraud_labels = []
    
    for idx, row in df.iterrows():
        customer_id = row['customer_id']
        
        # Fraud indicator flags
        early_default_90 = row['defaults_first_90_days'] >= DEFAULT_THRESHOLD_90  # 2+ defaults in 90 days
        severe_default_180 = row['defaults_first_180_days'] >= DEFAULT_THRESHOLD_180  # 3+ defaults in 180 days
        identity_mismatch = row['identity_mismatch_flag']
        
        # Additional strong fraud signals
        high_email_risk = row['email_risk_score'] > 0.7
        high_device_risk = row['device_risk_score'] > 0.7
        high_identity_risk = row['identity_risk_score'] > 0.7
        severe_breach = row['breach_severity_score'] > 0.8
        many_inquiries = row['credit_inquiries_90d'] > 5
        
        # Determine if fraud
        # Primary fraud indicators (strongest signals)
        primary_fraud_indicators = sum([early_default_90, severe_default_180, identity_mismatch])
        
        # Secondary fraud indicators
        secondary_fraud_indicators = sum([high_email_risk, high_device_risk, 
                                         high_identity_risk, severe_breach, many_inquiries])
        
        # Fraud determination rules:
        # 1. Any single primary indicator = likely fraud
        # 2. Identity mismatch + high risk scores = fraud
        # 3. Early defaults are strongest signal
        
        if early_default_90 or severe_default_180:
            # Clear fraud pattern - defaults
            is_fraud = True
            fraud_reason = []
            if early_default_90:
                fraud_reason.append('early_default_90d')
            if severe_default_180:
                fraud_reason.append('severe_default_180d')
            fraud_confidence = 0.95
            
        elif identity_mismatch and (high_identity_risk or secondary_fraud_indicators >= 2):
            # Identity fraud with supporting signals
            is_fraud = True
            fraud_reason = ['identity_mismatch']
            fraud_confidence = 0.85
            
        elif primary_fraud_indicators == 0 and secondary_fraud_indicators >= 4:
            # Multiple high-risk signals but no defaults yet (suspicious)
            is_fraud = True
            fraud_reason = ['multiple_risk_signals']
            fraud_confidence = 0.70
            
        else:
            # Not fraud
            is_fraud = False
            fraud_reason = []
            fraud_confidence = 0.0
        
        # Calculate fraud risk score (0-1) regardless of label
        # Weighted combination of all signals
        fraud_risk_score = (
            row['email_risk_score'] * 0.15 +
            row['device_risk_score'] * 0.15 +
            row['identity_risk_score'] * 0.25 +
            row['breach_severity_score'] * 0.10 +
            min(row['defaults_first_90_days'] / 5, 1.0) * 0.20 +
            min(row['credit_inquiries_90d'] / 10, 1.0) * 0.10 +
            (1 - row['credit_score'] / 850) * 0.05
        )
        fraud_risk_score = min(fraud_risk_score, 1.0)
        
        fraud_labels.append({
            'customer_id': customer_id,
            'is_fraud': is_fraud,
            'fraud_confidence': round(fraud_confidence, 4),
            'fraud_risk_score': round(fraud_risk_score, 4),
            'fraud_reason': ','.join(fraud_reason) if fraud_reason else 'none',
            'early_default_90d_flag': early_default_90,
            'severe_default_180d_flag': severe_default_180,
            'identity_mismatch_flag': identity_mismatch,
            'high_email_risk_flag': high_email_risk,
            'high_device_risk_flag': high_device_risk,
            'high_identity_risk_flag': high_identity_risk,
            'severe_breach_flag': severe_breach,
            'many_inquiries_flag': many_inquiries
        })
    
    df_labels = pd.DataFrame(fraud_labels)
    
    # Calculate actual fraud rate
    actual_fraud_rate = df_labels['is_fraud'].sum() / len(df_labels)
    
    # If fraud rate is too high/low, adjust by sampling
    target_fraud_count = int(len(df_labels) * FRAUD_RATE)
    current_fraud_count = df_labels['is_fraud'].sum()
    
    if current_fraud_count > target_fraud_count:
        # Too many frauds, demote some with lower confidence
        print(f"Adjusting fraud rate: {current_fraud_count} -> {target_fraud_count}")
        fraud_indices = df_labels[df_labels['is_fraud'] == True].index
        fraud_confidences = df_labels.loc[fraud_indices, 'fraud_confidence']
        
        # Keep highest confidence frauds, demote lowest confidence ones
        num_to_demote = current_fraud_count - target_fraud_count
        indices_to_demote = fraud_confidences.nsmallest(num_to_demote).index
        df_labels.loc[indices_to_demote, 'is_fraud'] = False
        df_labels.loc[indices_to_demote, 'fraud_confidence'] = 0.0
        
    elif current_fraud_count < target_fraud_count:
        # Too few frauds, promote some with highest risk scores
        print(f"Adjusting fraud rate: {current_fraud_count} -> {target_fraud_count}")
        non_fraud_indices = df_labels[df_labels['is_fraud'] == False].index
        risk_scores = df_labels.loc[non_fraud_indices, 'fraud_risk_score']
        
        # Promote highest risk non-frauds
        num_to_promote = target_fraud_count - current_fraud_count
        indices_to_promote = risk_scores.nlargest(num_to_promote).index
        df_labels.loc[indices_to_promote, 'is_fraud'] = True
        df_labels.loc[indices_to_promote, 'fraud_confidence'] = 0.60
        df_labels.loc[indices_to_promote, 'fraud_reason'] = 'high_risk_profile'
    
    # Final statistics
    final_fraud_rate = df_labels['is_fraud'].sum() / len(df_labels)
    
    print(f"\n{'='*60}")
    print("FRAUD LABELS SUMMARY")
    print(f"{'='*60}")
    print(f"Total Records: {len(df_labels):,}")
    print(f"\nFraud Statistics:")
    print(f"  Fraudulent applications: {df_labels['is_fraud'].sum():,} ({final_fraud_rate*100:.2f}%)")
    print(f"  Legitimate applications: {(~df_labels['is_fraud']).sum():,} ({(~df_labels['is_fraud']).sum()/len(df_labels)*100:.2f}%)")
    print(f"  Target fraud rate: {FRAUD_RATE*100:.1f}%")
    print(f"  Actual fraud rate: {final_fraud_rate*100:.2f}%")
    
    print(f"\nFraud Reasons (for fraud cases):")
    fraud_df = df_labels[df_labels['is_fraud'] == True]
    reason_counts = fraud_df['fraud_reason'].value_counts()
    for reason, count in reason_counts.items():
        print(f"  {reason}: {count} ({count/len(fraud_df)*100:.1f}%)")
    
    print(f"\nFraud Confidence (for fraud cases):")
    print(f"  Mean: {fraud_df['fraud_confidence'].mean():.4f}")
    print(f"  High confidence (>0.9): {(fraud_df['fraud_confidence'] > 0.9).sum()} ({(fraud_df['fraud_confidence'] > 0.9).sum()/len(fraud_df)*100:.1f}%)")
    print(f"  Medium confidence (0.7-0.9): {((fraud_df['fraud_confidence'] >= 0.7) & (fraud_df['fraud_confidence'] <= 0.9)).sum()}")
    print(f"  Lower confidence (<0.7): {(fraud_df['fraud_confidence'] < 0.7).sum()}")
    
    print(f"\nFraud Risk Score Distribution:")
    print(f"  Overall mean: {df_labels['fraud_risk_score'].mean():.4f}")
    print(f"  Fraud cases mean: {fraud_df['fraud_risk_score'].mean():.4f}")
    print(f"  Legitimate cases mean: {df_labels[df_labels['is_fraud'] == False]['fraud_risk_score'].mean():.4f}")
    
    print(f"\nPrimary Fraud Indicators:")
    print(f"  Early defaults (90d): {df_labels['early_default_90d_flag'].sum():,}")
    print(f"  Severe defaults (180d): {df_labels['severe_default_180d_flag'].sum():,}")
    print(f"  Identity mismatches: {df_labels['identity_mismatch_flag'].sum():,}")
    
    print(f"{'='*60}\n")
    
    return df_labels

def main():
    """Main execution function"""
    df = generate_fraud_labels()
    
    # Save to CSV
    output_path = CSV_FILES['fraud_labels']
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to: {output_path}")
    print(f"✓ Shape: {df.shape}")
    
    # Display sample frauds
    print(f"\nSample fraud cases (first 5):")
    frauds = df[df['is_fraud'] == True].head()
    print(frauds[['customer_id', 'is_fraud', 'fraud_confidence', 'fraud_risk_score', 
                  'fraud_reason']])
    
    # Display sample legitimate
    print(f"\nSample legitimate cases (first 5):")
    legit = df[df['is_fraud'] == False].head()
    print(legit[['customer_id', 'is_fraud', 'fraud_confidence', 'fraud_risk_score', 
                 'fraud_reason']])
    
    return df

if __name__ == "__main__":
    main()
