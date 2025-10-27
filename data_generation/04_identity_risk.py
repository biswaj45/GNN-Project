"""
Module 4: Generate Identity Risk Data  
Creates identity verification data with mismatches (fraud indicator)
"""

import pandas as pd
import numpy as np
from faker import Faker
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import CSV_FILES

np.random.seed(42)
fake = Faker()
Faker.seed(42)

def generate_ssn():
    """Generate a fake SSN-like identifier"""
    return f"{np.random.randint(100, 999)}-{np.random.randint(10, 99)}-{np.random.randint(1000, 9999)}"

def generate_identity_risk_data():
    """
    Generate identity verification data with intentional mismatches for fraud detection
    
    Returns:
        DataFrame with identity risk data
    """
    print("Generating identity risk data...")
    
    # Load applications
    apps_df = pd.read_csv(CSV_FILES['applications'])
    
    identity_data = []
    
    for idx, row in apps_df.iterrows():
        customer_id = row['customer_id']
        
        # Generate identity attributes
        ssn = generate_ssn()
        phone = fake.phone_number()
        address = fake.street_address()
        city = fake.city()
        state = row['state']  # Use same state from application
        
        # Identity verification scores (0-1, higher is better match)
        # Most customers have good verification, but some have mismatches (fraud)
        
        # Determine if this customer has identity issues (will contribute to fraud labels)
        # ~5% have severe identity mismatches
        has_severe_mismatch = np.random.random() < 0.05
        # ~10% have moderate issues  
        has_moderate_mismatch = np.random.random() < 0.10 and not has_severe_mismatch
        
        if has_severe_mismatch:
            # Severe identity issues - multiple failures
            ssn_match_score = np.random.uniform(0.0, 0.4)
            address_verification_score = np.random.uniform(0.0, 0.4)
            phone_verification_score = np.random.uniform(0.0, 0.4)
            identity_mismatch_flag = True
        elif has_moderate_mismatch:
            # Moderate issues - one or two failures
            ssn_match_score = np.random.uniform(0.3, 0.7)
            address_verification_score = np.random.uniform(0.3, 0.7)
            phone_verification_score = np.random.uniform(0.3, 0.7)
            # Randomly pick 1-2 to fail
            failures = np.random.choice([1, 2], p=[0.6, 0.4])
            if failures >= 1:
                if np.random.random() < 0.5:
                    ssn_match_score = np.random.uniform(0.0, 0.4)
                else:
                    address_verification_score = np.random.uniform(0.0, 0.4)
            if failures == 2:
                phone_verification_score = np.random.uniform(0.0, 0.4)
            identity_mismatch_flag = True
        else:
            # Good verification scores
            ssn_match_score = np.random.uniform(0.85, 1.0)
            address_verification_score = np.random.uniform(0.80, 1.0)
            phone_verification_score = np.random.uniform(0.80, 1.0)
            identity_mismatch_flag = False
        
        # Overall identity risk score (inverse of average verification scores)
        avg_verification = (ssn_match_score + address_verification_score + phone_verification_score) / 3
        identity_risk_score = 1 - avg_verification
        
        # Additional identity attributes
        # Number of previous addresses (more = potentially more suspicious if recent)
        num_previous_addresses = int(np.random.poisson(1.5))
        num_previous_addresses = min(num_previous_addresses, 10)
        
        # Time at current address (months)
        months_at_address = int(np.random.exponential(36))
        months_at_address = max(1, min(months_at_address, 360))  # 1 month to 30 years
        
        # Credit inquiries in last 90 days (high = suspicious)
        if has_severe_mismatch:
            credit_inquiries_90d = int(np.random.poisson(8))  # Many inquiries
        elif has_moderate_mismatch:
            credit_inquiries_90d = int(np.random.poisson(4))
        else:
            credit_inquiries_90d = int(np.random.poisson(1))
        credit_inquiries_90d = min(credit_inquiries_90d, 20)
        
        identity_data.append({
            'customer_id': customer_id,
            'ssn': ssn,
            'phone': phone,
            'address': address,
            'city': city,
            'state': state,
            'ssn_match_score': round(ssn_match_score, 4),
            'address_verification_score': round(address_verification_score, 4),
            'phone_verification_score': round(phone_verification_score, 4),
            'identity_risk_score': round(identity_risk_score, 4),
            'identity_mismatch_flag': identity_mismatch_flag,
            'num_previous_addresses': num_previous_addresses,
            'months_at_current_address': months_at_address,
            'credit_inquiries_90d': credit_inquiries_90d
        })
    
    df = pd.DataFrame(identity_data)
    
    # Statistics
    print(f"\n{'='*60}")
    print("IDENTITY RISK DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total Records: {len(df):,}")
    print(f"\nIdentity Mismatch Flags:")
    print(f"  Customers with mismatches: {df['identity_mismatch_flag'].sum():,} ({df['identity_mismatch_flag'].sum()/len(df)*100:.1f}%)")
    print(f"  Customers without issues: {(~df['identity_mismatch_flag']).sum():,} ({(~df['identity_mismatch_flag']).sum()/len(df)*100:.1f}%)")
    print(f"\nIdentity Risk Score:")
    print(f"  Mean: {df['identity_risk_score'].mean():.4f}")
    print(f"  Median: {df['identity_risk_score'].median():.4f}")
    print(f"  High risk (>0.5): {(df['identity_risk_score'] > 0.5).sum():,} ({(df['identity_risk_score'] > 0.5).sum()/len(df)*100:.1f}%)")
    print(f"\nVerification Scores (mean):")
    print(f"  SSN Match: {df['ssn_match_score'].mean():.4f}")
    print(f"  Address Verification: {df['address_verification_score'].mean():.4f}")
    print(f"  Phone Verification: {df['phone_verification_score'].mean():.4f}")
    print(f"\nCredit Inquiries (90 days):")
    print(f"  Mean: {df['credit_inquiries_90d'].mean():.2f}")
    print(f"  High inquiries (>5): {(df['credit_inquiries_90d'] > 5).sum():,} ({(df['credit_inquiries_90d'] > 5).sum()/len(df)*100:.1f}%)")
    print(f"\nMonths at Current Address:")
    print(f"  Mean: {df['months_at_current_address'].mean():.1f} months ({df['months_at_current_address'].mean()/12:.1f} years)")
    print(f"  Median: {df['months_at_current_address'].median():.1f} months")
    print(f"{'='*60}\n")
    
    return df

def main():
    """Main execution function"""
    df = generate_identity_risk_data()
    
    # Save to CSV
    output_path = CSV_FILES['identity_risk']
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to: {output_path}")
    print(f"✓ Shape: {df.shape}")
    
    # Display sample
    print(f"\nSample data (first 5 rows):")
    print(df[['customer_id', 'ssn_match_score', 'address_verification_score', 
              'phone_verification_score', 'identity_risk_score', 'identity_mismatch_flag']].head())
    
    # Show examples of mismatches
    print(f"\nSample identity mismatches (fraud indicators):")
    mismatches = df[df['identity_mismatch_flag'] == True].head()
    print(mismatches[['customer_id', 'ssn_match_score', 'address_verification_score', 
                      'phone_verification_score', 'identity_risk_score']])
    
    return df

if __name__ == "__main__":
    main()
