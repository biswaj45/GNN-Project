"""
Module 2: Generate Email Risk Data
Creates email addresses with risk scores, some shared among customers (fraud rings)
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

def generate_email_risk_data():
    """
    Generate email risk data with some shared emails (fraud ring indicator)
    
    Returns:
        DataFrame with email risk data
    """
    print("Generating email risk data...")
    
    # Load applications to get customer IDs
    apps_df = pd.read_csv(CSV_FILES['applications'])
    num_customers = len(apps_df)
    
    # Generate unique emails (fewer than customers to create sharing)
    # ~85% customers have unique emails, 15% share emails
    num_unique_emails = int(num_customers * 0.85)
    num_shared_emails = int(num_customers * 0.15)
    
    email_data = []
    unique_emails_used = set()
    
    # Common email domains with reputation
    email_domains = {
        'gmail.com': 0.85,
        'yahoo.com': 0.80,
        'outlook.com': 0.82,
        'hotmail.com': 0.75,
        'aol.com': 0.70,
        'icloud.com': 0.88,
        'protonmail.com': 0.90,
        # Suspicious domains
        'tempmail.com': 0.25,
        'throwaway.email': 0.15,
        'guerrillamail.com': 0.20,
        '10minutemail.com': 0.10,
    }
    
    # Generate unique emails for most customers
    for i in range(num_unique_emails):
        customer_id = apps_df.iloc[i]['customer_id']
        
        # Select domain (90% legitimate, 10% suspicious)
        if np.random.random() < 0.90:
            domain = np.random.choice(list(email_domains.keys())[:7])
        else:
            domain = np.random.choice(list(email_domains.keys())[7:])
        
        domain_reputation = email_domains[domain]
        
        # Generate unique email
        while True:
            email = fake.email().split('@')[0] + '@' + domain
            if email not in unique_emails_used:
                unique_emails_used.add(email)
                break
        
        # Email age (days since created)
        email_age_days = int(np.random.exponential(800))  # Average ~2 years
        email_age_days = min(email_age_days, 3650)  # Max 10 years
        
        # Calculate risk score (0-1, lower is better)
        # Based on: domain reputation, email age, randomness
        age_factor = min(email_age_days / 365, 1.0)  # Older = better
        base_risk = 1 - domain_reputation
        age_adjustment = base_risk * (1 - age_factor * 0.5)  # Age reduces risk
        
        # Add some random variation
        email_risk_score = age_adjustment + np.random.normal(0, 0.05)
        email_risk_score = max(0, min(1, email_risk_score))
        
        email_data.append({
            'customer_id': customer_id,
            'email': email,
            'email_risk_score': round(email_risk_score, 4),
            'email_age_days': email_age_days,
            'domain_reputation_score': round(domain_reputation, 4)
        })
    
    # Generate shared emails (fraud ring indicator)
    # Create fraud rings of 2-5 people sharing email
    remaining_customers = apps_df.iloc[num_unique_emails:]['customer_id'].tolist()
    
    while remaining_customers:
        # Ring size (2-5 customers)
        ring_size = min(np.random.choice([2, 3, 4, 5], p=[0.5, 0.3, 0.15, 0.05]), len(remaining_customers))
        ring_customers = remaining_customers[:ring_size]
        remaining_customers = remaining_customers[ring_size:]
        
        # Shared email for this ring (more likely suspicious domain)
        if np.random.random() < 0.3:  # 30% fraud rings use suspicious domains
            domain = np.random.choice(list(email_domains.keys())[7:])
        else:
            domain = np.random.choice(list(email_domains.keys())[:7])
        
        domain_reputation = email_domains[domain]
        
        # Generate shared email
        shared_email = fake.email().split('@')[0] + '_shared' + '@' + domain
        
        # Shared emails tend to be newer (more suspicious)
        email_age_days = int(np.random.exponential(200))  # Newer accounts
        email_age_days = min(email_age_days, 1825)  # Max 5 years
        
        # Higher risk for shared emails
        age_factor = min(email_age_days / 365, 1.0)
        base_risk = 1 - domain_reputation
        age_adjustment = base_risk * (1 - age_factor * 0.3)  # Less age benefit
        
        email_risk_score = age_adjustment + 0.2 + np.random.normal(0, 0.05)  # +0.2 for sharing
        email_risk_score = max(0, min(1, email_risk_score))
        
        # Add same email for all customers in ring
        for customer_id in ring_customers:
            email_data.append({
                'customer_id': customer_id,
                'email': shared_email,
                'email_risk_score': round(email_risk_score, 4),
                'email_age_days': email_age_days,
                'domain_reputation_score': round(domain_reputation, 4)
            })
    
    df = pd.DataFrame(email_data)
    
    # Statistics
    email_sharing_stats = df.groupby('email').size()
    shared_emails = email_sharing_stats[email_sharing_stats > 1]
    
    print(f"\n{'='*60}")
    print("EMAIL RISK DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total Customer-Email Records: {len(df):,}")
    print(f"Unique Emails: {df['email'].nunique():,}")
    print(f"Shared Emails: {len(shared_emails):,}")
    print(f"  - Customers sharing emails: {df[df['email'].isin(shared_emails.index)].shape[0]:,}")
    print(f"  - Avg customers per shared email: {shared_emails.mean():.2f}")
    print(f"  - Max customers sharing one email: {shared_emails.max()}")
    print(f"\nEmail Risk Score:")
    print(f"  Mean: {df['email_risk_score'].mean():.4f}")
    print(f"  Median: {df['email_risk_score'].median():.4f}")
    print(f"  High risk (>0.7): {(df['email_risk_score'] > 0.7).sum():,} ({(df['email_risk_score'] > 0.7).sum()/len(df)*100:.1f}%)")
    print(f"\nEmail Age:")
    print(f"  Mean: {df['email_age_days'].mean():.0f} days ({df['email_age_days'].mean()/365:.1f} years)")
    print(f"  Median: {df['email_age_days'].median():.0f} days")
    print(f"\nDomain Reputation:")
    print(f"  Mean: {df['domain_reputation_score'].mean():.4f}")
    print(f"{'='*60}\n")
    
    return df

def main():
    """Main execution function"""
    df = generate_email_risk_data()
    
    # Save to CSV
    output_path = CSV_FILES['email_risk']
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to: {output_path}")
    print(f"✓ Shape: {df.shape}")
    
    # Display sample
    print(f"\nSample data (first 5 rows):")
    print(df.head())
    
    # Show some shared emails
    shared_emails = df.groupby('email').size()
    shared_emails = shared_emails[shared_emails > 1].head()
    if len(shared_emails) > 0:
        print(f"\nSample shared emails (fraud ring indicators):")
        for email, count in shared_emails.items():
            print(f"  {email}: {count} customers")
    
    return df

if __name__ == "__main__":
    main()
