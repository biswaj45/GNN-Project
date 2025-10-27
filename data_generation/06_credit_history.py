"""
Module 6: Generate Credit History Data
Creates credit scores, payment history, and defaults (used for fraud label generation)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import CSV_FILES

np.random.seed(42)

def generate_payment_events(application_date, num_events, early_default_pattern=False):
    """
    Generate payment events (on-time or default) after application date
    
    Args:
        application_date: Date of application
        num_events: Number of payment events to generate
        early_default_pattern: If True, generate early defaults (fraud pattern)
    
    Returns:
        List of payment events with dates and statuses
    """
    app_date = datetime.strptime(application_date, '%Y-%m-%d')
    events = []
    
    for i in range(num_events):
        # Payment due roughly monthly
        days_after = 30 * (i + 1) + np.random.randint(-5, 5)
        event_date = app_date + timedelta(days=days_after)
        
        if early_default_pattern and i < 6:  # First 6 months
            # High probability of default for fraud cases
            is_default = np.random.random() < 0.7
        else:
            # Normal default probability
            is_default = np.random.random() < 0.05
        
        events.append({
            'days_after_application': days_after,
            'event_date': event_date.strftime('%Y-%m-%d'),
            'is_default': is_default
        })
    
    return events

def generate_credit_history_data():
    """
    Generate credit history with defaults that will be used for fraud labels
    
    Returns:
        DataFrame with credit history data
    """
    print("Generating credit history data...")
    
    # Load applications
    apps_df = pd.read_csv(CSV_FILES['applications'])
    
    # Load identity risk to correlate with credit
    identity_df = pd.read_csv(CSV_FILES['identity_risk'])
    
    credit_data = []
    detailed_defaults = []  # Store detailed default events
    
    for idx, row in apps_df.iterrows():
        customer_id = row['customer_id']
        application_date = row['application_date']
        app_date = datetime.strptime(application_date, '%Y-%m-%d')
        
        # Get identity risk
        identity_risk = identity_df[identity_df['customer_id'] == customer_id]['identity_risk_score'].values[0]
        
        # Credit score (300-850)
        # Lower credit scores for high identity risk
        if identity_risk > 0.7:
            credit_score = int(np.random.normal(580, 40))
        elif identity_risk > 0.5:
            credit_score = int(np.random.normal(650, 50))
        else:
            credit_score = int(np.random.normal(720, 60))
        credit_score = max(300, min(850, credit_score))
        
        # Determine if this will be an early defaulter (fraud pattern)
        # We'll target ~2-3% to have early default patterns
        will_be_early_defaulter = np.random.random() < 0.025
        
        # Number of payment periods to simulate (6-18 months of history)
        num_payment_periods = np.random.randint(6, 19)
        
        # Generate payment events
        payment_events = generate_payment_events(
            application_date,
            num_payment_periods,
            early_default_pattern=will_be_early_defaulter
        )
        
        # Count defaults in different time windows
        defaults_90d = sum(1 for e in payment_events if e['days_after_application'] <= 90 and e['is_default'])
        defaults_180d = sum(1 for e in payment_events if e['days_after_application'] <= 180 and e['is_default'])
        total_defaults = sum(1 for e in payment_events if e['is_default'])
        
        # Store detailed defaults for this customer
        for event in payment_events:
            if event['is_default']:
                detailed_defaults.append({
                    'customer_id': customer_id,
                    'default_date': event['event_date'],
                    'days_after_application': event['days_after_application']
                })
        
        # Payment history score (0-100, higher is better)
        if total_defaults == 0:
            payment_history_score = np.random.uniform(90, 100)
        else:
            default_rate = total_defaults / num_payment_periods
            payment_history_score = max(0, 90 - (default_rate * 200))
            payment_history_score += np.random.uniform(-5, 5)
        payment_history_score = max(0, min(100, payment_history_score))
        
        # Credit utilization ratio (0-1, lower is better)
        if credit_score < 600:
            utilization_ratio = np.random.uniform(0.7, 1.0)
        elif credit_score < 700:
            utilization_ratio = np.random.uniform(0.4, 0.8)
        else:
            utilization_ratio = np.random.uniform(0.1, 0.5)
        
        # Number of open credit accounts
        num_credit_accounts = int(np.random.poisson(4)) + 1
        num_credit_accounts = min(num_credit_accounts, 15)
        
        # Total credit history length (months)
        credit_history_months = int(np.random.exponential(60)) + 12
        credit_history_months = min(credit_history_months, 360)  # Max 30 years
        
        # Delinquencies in last 2 years
        delinquencies_2y = total_defaults
        
        credit_data.append({
            'customer_id': customer_id,
            'credit_score': credit_score,
            'payment_history_score': round(payment_history_score, 2),
            'utilization_ratio': round(utilization_ratio, 4),
            'num_credit_accounts': num_credit_accounts,
            'credit_history_months': credit_history_months,
            'delinquencies_2y': delinquencies_2y,
            'defaults_first_90_days': defaults_90d,
            'defaults_first_180_days': defaults_180d,
            'total_defaults': total_defaults,
            'total_payment_periods': num_payment_periods
        })
    
    df_credit = pd.DataFrame(credit_data)
    df_defaults = pd.DataFrame(detailed_defaults)
    
    # Statistics
    print(f"\n{'='*60}")
    print("CREDIT HISTORY DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total Records: {len(df_credit):,}")
    print(f"\nCredit Score:")
    print(f"  Mean: {df_credit['credit_score'].mean():.0f}")
    print(f"  Median: {df_credit['credit_score'].median():.0f}")
    print(f"  Range: {df_credit['credit_score'].min()} - {df_credit['credit_score'].max()}")
    print(f"  Subprime (<620): {(df_credit['credit_score'] < 620).sum():,} ({(df_credit['credit_score'] < 620).sum()/len(df_credit)*100:.1f}%)")
    print(f"\nPayment History Score:")
    print(f"  Mean: {df_credit['payment_history_score'].mean():.2f}")
    print(f"  Poor (<60): {(df_credit['payment_history_score'] < 60).sum():,}")
    print(f"\nDefaults:")
    print(f"  Total default events: {df_defaults.shape[0]:,}")
    print(f"  Customers with ANY defaults: {(df_credit['total_defaults'] > 0).sum():,} ({(df_credit['total_defaults'] > 0).sum()/len(df_credit)*100:.1f}%)")
    print(f"  Customers with 2+ defaults in first 90 days: {(df_credit['defaults_first_90_days'] >= 2).sum():,} ({(df_credit['defaults_first_90_days'] >= 2).sum()/len(df_credit)*100:.1f}%)")
    print(f"  Customers with 3+ defaults in first 180 days: {(df_credit['defaults_first_180_days'] >= 3).sum():,} ({(df_credit['defaults_first_180_days'] >= 3).sum()/len(df_credit)*100:.1f}%)")
    print(f"\nUtilization Ratio:")
    print(f"  Mean: {df_credit['utilization_ratio'].mean():.4f}")
    print(f"  High utilization (>0.8): {(df_credit['utilization_ratio'] > 0.8).sum():,}")
    print(f"\nCredit History Length:")
    print(f"  Mean: {df_credit['credit_history_months'].mean():.0f} months ({df_credit['credit_history_months'].mean()/12:.1f} years)")
    print(f"{'='*60}\n")
    
    return df_credit, df_defaults

def main():
    """Main execution function"""
    df_credit, df_defaults = generate_credit_history_data()
    
    # Save main credit data to CSV
    output_path = CSV_FILES['credit_history']
    df_credit.to_csv(output_path, index=False)
    print(f"✓ Credit data saved to: {output_path}")
    print(f"✓ Shape: {df_credit.shape}")
    
    # Save detailed defaults to separate file
    defaults_path = CSV_FILES['credit_history'].parent / '06_detailed_defaults.csv'
    df_defaults.to_csv(defaults_path, index=False)
    print(f"✓ Detailed defaults saved to: {defaults_path}")
    print(f"✓ Shape: {df_defaults.shape}")
    
    # Display sample
    print(f"\nSample credit data (first 5 rows):")
    print(df_credit[['customer_id', 'credit_score', 'payment_history_score', 
                     'defaults_first_90_days', 'defaults_first_180_days', 'total_defaults']].head())
    
    # Show examples of early defaulters (fraud pattern)
    print(f"\nSample early defaulters (fraud pattern - 2+ defaults in 90 days):")
    early_defaulters = df_credit[df_credit['defaults_first_90_days'] >= 2].head()
    print(early_defaulters[['customer_id', 'credit_score', 'defaults_first_90_days', 
                            'defaults_first_180_days', 'total_defaults']])
    
    return df_credit, df_defaults

if __name__ == "__main__":
    main()
