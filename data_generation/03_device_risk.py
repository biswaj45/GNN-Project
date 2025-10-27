"""
Module 3: Generate Device Risk Data
Creates device fingerprints with risk scores, some shared among customers (fraud rings)
"""

import pandas as pd
import numpy as np
import hashlib
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.config import CSV_FILES

np.random.seed(42)

def generate_device_fingerprint():
    """Generate a realistic device fingerprint hash"""
    random_bytes = np.random.bytes(16)
    return hashlib.md5(random_bytes).hexdigest()

def generate_device_risk_data():
    """
    Generate device risk data with some shared devices (fraud ring indicator)
    
    Returns:
        DataFrame with device risk data
    """
    print("Generating device risk data...")
    
    # Load applications
    apps_df = pd.read_csv(CSV_FILES['applications'])
    num_customers = len(apps_df)
    
    # Device types and their trust levels
    device_types = {
        'Desktop': 0.85,
        'Laptop': 0.88,
        'Mobile_iOS': 0.90,
        'Mobile_Android': 0.82,
        'Tablet_iOS': 0.88,
        'Tablet_Android': 0.80,
        'Unknown': 0.40,
    }
    
    # Operating systems
    operating_systems = {
        'Windows 10': 0.85,
        'Windows 11': 0.88,
        'macOS': 0.92,
        'iOS 17': 0.93,
        'iOS 16': 0.91,
        'Android 14': 0.85,
        'Android 13': 0.83,
        'Android 12': 0.80,
        'Linux': 0.75,
        'Unknown': 0.30,
    }
    
    # Browsers
    browsers = {
        'Chrome': 0.85,
        'Safari': 0.90,
        'Firefox': 0.87,
        'Edge': 0.86,
        'Opera': 0.82,
        'Samsung Internet': 0.80,
        'Unknown': 0.35,
    }
    
    # ~80% customers have unique devices, 20% share devices
    num_unique_devices = int(num_customers * 0.80)
    
    device_data = []
    
    # Generate unique devices for most customers
    for i in range(num_unique_devices):
        customer_id = apps_df.iloc[i]['customer_id']
        
        # Select device characteristics
        device_type = np.random.choice(list(device_types.keys()), 
                                      p=[0.25, 0.25, 0.20, 0.15, 0.05, 0.05, 0.05])
        
        # OS depends on device type
        if 'iOS' in device_type:
            os = np.random.choice(['iOS 17', 'iOS 16'], p=[0.6, 0.4])
        elif 'Android' in device_type:
            os = np.random.choice(['Android 14', 'Android 13', 'Android 12'], p=[0.4, 0.35, 0.25])
        elif device_type in ['Desktop', 'Laptop']:
            os = np.random.choice(['Windows 11', 'Windows 10', 'macOS', 'Linux'], 
                                p=[0.35, 0.35, 0.25, 0.05])
        else:
            os = 'Unknown'
        
        # Browser depends on OS
        if 'iOS' in os or 'macOS' in os:
            browser = np.random.choice(['Safari', 'Chrome', 'Firefox'], p=[0.6, 0.3, 0.1])
        elif 'Android' in os:
            browser = np.random.choice(['Chrome', 'Samsung Internet', 'Firefox'], p=[0.6, 0.3, 0.1])
        elif 'Windows' in os:
            browser = np.random.choice(['Chrome', 'Edge', 'Firefox'], p=[0.5, 0.35, 0.15])
        else:
            browser = np.random.choice(list(browsers.keys()))
        
        device_fingerprint = generate_device_fingerprint()
        
        # Device age (days since first seen)
        device_age_days = int(np.random.exponential(600))
        device_age_days = min(device_age_days, 2555)  # Max 7 years
        
        # Calculate device trust score (0-1, higher is better)
        device_type_trust = device_types.get(device_type, 0.5)
        os_trust = operating_systems.get(os, 0.5)
        browser_trust = browsers.get(browser, 0.5)
        
        # Age factor (older devices more trusted)
        age_factor = min(device_age_days / 365, 1.0)
        
        device_trust_score = (device_type_trust * 0.3 + 
                             os_trust * 0.3 + 
                             browser_trust * 0.2 + 
                             age_factor * 0.2)
        device_trust_score += np.random.normal(0, 0.03)
        device_trust_score = max(0, min(1, device_trust_score))
        
        # Device risk score (inverse of trust)
        device_risk_score = 1 - device_trust_score
        
        device_data.append({
            'customer_id': customer_id,
            'device_fingerprint': device_fingerprint,
            'device_type': device_type,
            'operating_system': os,
            'browser': browser,
            'device_age_days': device_age_days,
            'device_trust_score': round(device_trust_score, 4),
            'device_risk_score': round(device_risk_score, 4)
        })
    
    # Generate shared devices (fraud ring indicator)
    remaining_customers = apps_df.iloc[num_unique_devices:]['customer_id'].tolist()
    
    while remaining_customers:
        # Ring size (2-4 customers typically share a device in fraud)
        ring_size = min(np.random.choice([2, 3, 4], p=[0.6, 0.3, 0.1]), len(remaining_customers))
        ring_customers = remaining_customers[:ring_size]
        remaining_customers = remaining_customers[ring_size:]
        
        # Shared device (more likely to be suspicious)
        # Fraudsters often use unknown/emulated devices
        if np.random.random() < 0.25:  # 25% use unknown/suspicious devices
            device_type = 'Unknown'
            os = 'Unknown'
            browser = 'Unknown'
        else:
            device_type = np.random.choice(['Desktop', 'Laptop', 'Mobile_Android'])
            if device_type == 'Mobile_Android':
                os = np.random.choice(['Android 14', 'Android 13'])
                browser = 'Chrome'
            else:
                os = np.random.choice(['Windows 10', 'Windows 11'])
                browser = np.random.choice(['Chrome', 'Edge'])
        
        shared_fingerprint = generate_device_fingerprint()
        
        # Shared devices tend to be newer (less history)
        device_age_days = int(np.random.exponential(180))
        device_age_days = min(device_age_days, 1095)  # Max 3 years
        
        # Lower trust for shared devices
        device_type_trust = device_types.get(device_type, 0.5)
        os_trust = operating_systems.get(os, 0.5)
        browser_trust = browsers.get(browser, 0.5)
        age_factor = min(device_age_days / 365, 1.0)
        
        device_trust_score = (device_type_trust * 0.3 + 
                             os_trust * 0.3 + 
                             browser_trust * 0.2 + 
                             age_factor * 0.15) * 0.8  # 20% penalty for sharing
        device_trust_score += np.random.normal(0, 0.03)
        device_trust_score = max(0, min(1, device_trust_score))
        
        device_risk_score = 1 - device_trust_score
        
        # Add same device for all customers in ring
        for customer_id in ring_customers:
            device_data.append({
                'customer_id': customer_id,
                'device_fingerprint': shared_fingerprint,
                'device_type': device_type,
                'operating_system': os,
                'browser': browser,
                'device_age_days': device_age_days,
                'device_trust_score': round(device_trust_score, 4),
                'device_risk_score': round(device_risk_score, 4)
            })
    
    df = pd.DataFrame(device_data)
    
    # Statistics
    device_sharing_stats = df.groupby('device_fingerprint').size()
    shared_devices = device_sharing_stats[device_sharing_stats > 1]
    
    print(f"\n{'='*60}")
    print("DEVICE RISK DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total Customer-Device Records: {len(df):,}")
    print(f"Unique Devices: {df['device_fingerprint'].nunique():,}")
    print(f"Shared Devices: {len(shared_devices):,}")
    print(f"  - Customers sharing devices: {df[df['device_fingerprint'].isin(shared_devices.index)].shape[0]:,}")
    print(f"  - Avg customers per shared device: {shared_devices.mean():.2f}")
    print(f"  - Max customers sharing one device: {shared_devices.max()}")
    print(f"\nDevice Risk Score:")
    print(f"  Mean: {df['device_risk_score'].mean():.4f}")
    print(f"  Median: {df['device_risk_score'].median():.4f}")
    print(f"  High risk (>0.6): {(df['device_risk_score'] > 0.6).sum():,} ({(df['device_risk_score'] > 0.6).sum()/len(df)*100:.1f}%)")
    print(f"\nDevice Trust Score:")
    print(f"  Mean: {df['device_trust_score'].mean():.4f}")
    print(f"\nDevice Age:")
    print(f"  Mean: {df['device_age_days'].mean():.0f} days ({df['device_age_days'].mean()/365:.1f} years)")
    print(f"  Median: {df['device_age_days'].median():.0f} days")
    print(f"\nDevice Types:")
    print(df['device_type'].value_counts().head())
    print(f"{'='*60}\n")
    
    return df

def main():
    """Main execution function"""
    df = generate_device_risk_data()
    
    # Save to CSV
    output_path = CSV_FILES['device_risk']
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to: {output_path}")
    print(f"✓ Shape: {df.shape}")
    
    # Display sample
    print(f"\nSample data (first 5 rows):")
    print(df.head())
    
    # Show some shared devices
    shared_devices = df.groupby('device_fingerprint').size()
    shared_devices = shared_devices[shared_devices > 1].head()
    if len(shared_devices) > 0:
        print(f"\nSample shared devices (fraud ring indicators):")
        for fingerprint, count in shared_devices.items():
            print(f"  {fingerprint}: {count} customers")
    
    return df

if __name__ == "__main__":
    main()
