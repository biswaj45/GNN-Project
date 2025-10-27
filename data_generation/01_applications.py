"""
Module 1: Generate Synthetic Customer Application Data
Generates 10,000 customer loan/credit applications with realistic demographics
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from faker import Faker
import sys
from pathlib import Path

# Add parent directory to path for config imports
sys.path.append(str(Path(__file__).parent.parent))
from config.config import NUM_APPLICATIONS, DATA_DIR, CSV_FILES

# Set random seed for reproducibility
np.random.seed(42)
fake = Faker()
Faker.seed(42)

def generate_application_data(num_applications=NUM_APPLICATIONS):
    """
    Generate synthetic customer application data
    
    Returns:
        DataFrame with application data
    """
    print(f"Generating {num_applications} customer applications...")
    
    # Generate application dates over the past 2 years
    end_date = datetime(2025, 10, 1)
    start_date = end_date - timedelta(days=730)
    
    applications = []
    
    for i in range(num_applications):
        customer_id = f"CUST_{i+1:06d}"
        
        # Application date
        days_ago = np.random.randint(0, 730)
        application_date = end_date - timedelta(days=days_ago)
        
        # Demographics
        age = int(np.random.normal(40, 12))
        age = max(18, min(80, age))  # Clamp between 18-80
        
        # Income - log normal distribution
        income = int(np.random.lognormal(10.7, 0.6))  # Mean ~$50k, varies widely
        income = max(15000, min(500000, income))
        
        # Employment length (years)
        employment_length = max(0, int(np.random.exponential(5)))
        employment_length = min(employment_length, age - 18)
        
        # Application amount - correlated with income
        income_ratio = np.random.uniform(0.1, 0.5)  # 10-50% of annual income
        application_amount = int(income * income_ratio)
        application_amount = max(1000, min(100000, application_amount))
        
        # State (using US states for realism)
        state = fake.state_abbr()
        
        # ZIP code
        zip_code = fake.zipcode()
        
        # Purpose of loan/credit
        purposes = ['debt_consolidation', 'credit_card', 'home_improvement', 
                   'major_purchase', 'medical', 'business', 'other']
        purpose = np.random.choice(purposes, p=[0.3, 0.25, 0.15, 0.1, 0.08, 0.07, 0.05])
        
        applications.append({
            'customer_id': customer_id,
            'application_date': application_date.strftime('%Y-%m-%d'),
            'application_amount': application_amount,
            'age': age,
            'income': income,
            'employment_length_years': employment_length,
            'state': state,
            'zip_code': zip_code,
            'purpose': purpose
        })
    
    df = pd.DataFrame(applications)
    
    # Add some basic statistics
    print(f"\n{'='*60}")
    print("APPLICATION DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total Applications: {len(df):,}")
    print(f"\nApplication Amount:")
    print(f"  Mean: ${df['application_amount'].mean():,.2f}")
    print(f"  Median: ${df['application_amount'].median():,.2f}")
    print(f"  Range: ${df['application_amount'].min():,.2f} - ${df['application_amount'].max():,.2f}")
    print(f"\nIncome:")
    print(f"  Mean: ${df['income'].mean():,.2f}")
    print(f"  Median: ${df['income'].median():,.2f}")
    print(f"\nAge:")
    print(f"  Mean: {df['age'].mean():.1f} years")
    print(f"  Range: {df['age'].min()} - {df['age'].max()} years")
    print(f"\nEmployment Length:")
    print(f"  Mean: {df['employment_length_years'].mean():.1f} years")
    print(f"\nTop Purposes:")
    print(df['purpose'].value_counts().head())
    print(f"{'='*60}\n")
    
    return df

def main():
    """Main execution function"""
    # Generate data
    df = generate_application_data()
    
    # Save to CSV
    output_path = CSV_FILES['applications']
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to: {output_path}")
    print(f"✓ Shape: {df.shape}")
    print(f"✓ Columns: {list(df.columns)}")
    
    # Display sample
    print(f"\nSample data (first 5 rows):")
    print(df.head())
    
    return df

if __name__ == "__main__":
    main()
