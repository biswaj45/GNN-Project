"""
Module 5: Generate Breach Data
Creates breach indicators for compromised credentials
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import CSV_FILES

np.random.seed(42)

def generate_breach_data():
    """
    Generate breach data - not all customers have breaches
    
    Returns:
        DataFrame with breach data
    """
    print("Generating breach data...")
    
    # Load existing data
    apps_df = pd.read_csv(CSV_FILES['applications'])
    email_df = pd.read_csv(CSV_FILES['email_risk'])
    identity_df = pd.read_csv(CSV_FILES['identity_risk'])
    
    # Merge to get emails and phones
    data = apps_df.merge(email_df[['customer_id', 'email']], on='customer_id')
    data = data.merge(identity_df[['customer_id', 'phone']], on='customer_id')
    
    # Only ~30% of customers have breach history
    breach_probability = 0.30
    has_breach = np.random.random(len(data)) < breach_probability
    
    breach_data = []
    end_date = datetime(2025, 10, 1)
    
    for idx, row in data.iterrows():
        if not has_breach[idx]:
            # No breach for this customer
            breach_data.append({
                'customer_id': row['customer_id'],
                'email': row['email'],
                'phone': row['phone'],
                'has_breach': False,
                'breach_count': 0,
                'days_since_last_breach': None,
                'breach_severity_score': 0.0,
                'email_compromised': False,
                'phone_compromised': False,
                'password_compromised': False,
                'ssn_compromised': False
            })
        else:
            # Customer has breach history
            # Number of breaches (1-5)
            breach_count = int(np.random.exponential(1.5)) + 1
            breach_count = min(breach_count, 5)
            
            # Days since last breach (more recent = worse)
            days_since_breach = int(np.random.exponential(400))
            days_since_breach = max(1, min(days_since_breach, 2190))  # 1 day to 6 years
            
            # What was compromised
            email_compromised = np.random.random() < 0.9  # 90% of breaches include email
            password_compromised = np.random.random() < 0.85  # 85% include password
            phone_compromised = np.random.random() < 0.4  # 40% include phone
            ssn_compromised = np.random.random() < 0.15  # 15% include SSN (severe)
            
            # Calculate breach severity score (0-1, higher is worse)
            # Based on: recency, count, what was compromised
            recency_factor = max(0, 1 - (days_since_breach / 730))  # 2 years decay
            count_factor = min(breach_count / 5, 1.0)
            
            compromise_score = 0
            if email_compromised:
                compromise_score += 0.2
            if password_compromised:
                compromise_score += 0.3
            if phone_compromised:
                compromise_score += 0.25
            if ssn_compromised:
                compromise_score += 0.4  # Severe
            
            breach_severity_score = (recency_factor * 0.4 + 
                                    count_factor * 0.3 + 
                                    compromise_score * 0.3)
            breach_severity_score = min(breach_severity_score, 1.0)
            
            breach_data.append({
                'customer_id': row['customer_id'],
                'email': row['email'],
                'phone': row['phone'],
                'has_breach': True,
                'breach_count': breach_count,
                'days_since_last_breach': days_since_breach,
                'breach_severity_score': round(breach_severity_score, 4),
                'email_compromised': email_compromised,
                'phone_compromised': phone_compromised,
                'password_compromised': password_compromised,
                'ssn_compromised': ssn_compromised
            })
    
    df = pd.DataFrame(breach_data)
    
    # Statistics
    breached_customers = df[df['has_breach'] == True]
    
    print(f"\n{'='*60}")
    print("BREACH DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total Records: {len(df):,}")
    print(f"\nBreach Status:")
    print(f"  Customers with breach history: {df['has_breach'].sum():,} ({df['has_breach'].sum()/len(df)*100:.1f}%)")
    print(f"  Customers without breaches: {(~df['has_breach']).sum():,} ({(~df['has_breach']).sum()/len(df)*100:.1f}%)")
    
    if len(breached_customers) > 0:
        print(f"\nBreach Details (for affected customers):")
        print(f"  Avg breaches per customer: {breached_customers['breach_count'].mean():.2f}")
        print(f"  Max breaches for one customer: {breached_customers['breach_count'].max()}")
        print(f"  Avg days since last breach: {breached_customers['days_since_last_breach'].mean():.0f} ({breached_customers['days_since_last_breach'].mean()/365:.1f} years)")
        print(f"\nBreach Severity Score:")
        print(f"  Mean: {df['breach_severity_score'].mean():.4f}")
        print(f"  Mean (only breached): {breached_customers['breach_severity_score'].mean():.4f}")
        print(f"  High severity (>0.7): {(df['breach_severity_score'] > 0.7).sum():,} ({(df['breach_severity_score'] > 0.7).sum()/len(df)*100:.1f}%)")
        print(f"\nCompromised Data Types:")
        print(f"  Email: {breached_customers['email_compromised'].sum():,} ({breached_customers['email_compromised'].sum()/len(breached_customers)*100:.1f}% of breached)")
        print(f"  Password: {breached_customers['password_compromised'].sum():,} ({breached_customers['password_compromised'].sum()/len(breached_customers)*100:.1f}% of breached)")
        print(f"  Phone: {breached_customers['phone_compromised'].sum():,} ({breached_customers['phone_compromised'].sum()/len(breached_customers)*100:.1f}% of breached)")
        print(f"  SSN: {breached_customers['ssn_compromised'].sum():,} ({breached_customers['ssn_compromised'].sum()/len(breached_customers)*100:.1f}% of breached)")
    print(f"{'='*60}\n")
    
    return df

def main():
    """Main execution function"""
    df = generate_breach_data()
    
    # Save to CSV
    output_path = CSV_FILES['breach_data']
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to: {output_path}")
    print(f"✓ Shape: {df.shape}")
    
    # Display sample
    print(f"\nSample data (customers with breaches):")
    breached = df[df['has_breach'] == True].head()
    print(breached[['customer_id', 'breach_count', 'days_since_last_breach', 
                    'breach_severity_score', 'email_compromised', 'ssn_compromised']])
    
    return df

if __name__ == "__main__":
    main()
