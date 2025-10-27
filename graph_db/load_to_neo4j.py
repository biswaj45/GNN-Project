"""
Module: Neo4j Graph Database Loader
Loads all CSV data into Neo4j graph database with nodes and weighted edges
"""

import pandas as pd
import numpy as np
from neo4j import GraphDatabase
import sys
from pathlib import Path
from tqdm import tqdm
import time

sys.path.append(str(Path(__file__).parent.parent))
from config.config import (CSV_FILES, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

class Neo4jGraphLoader:
    """Loads fraud detection data into Neo4j graph database"""
    
    def __init__(self, uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD):
        """Initialize Neo4j connection"""
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        
    def connect(self):
        """Establish connection to Neo4j"""
        try:
            print(f"Connecting to Neo4j at {self.uri}...")
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Test connection
            with self.driver.session() as session:
                result = session.run("RETURN 1 as test")
                result.single()
            print("✓ Connected to Neo4j successfully")
            return True
        except Exception as e:
            print(f"✗ Failed to connect to Neo4j: {e}")
            print("\n" + "="*70)
            print("SETUP INSTRUCTIONS:")
            print("="*70)
            print("Option 1: Start Neo4j with Docker")
            print("  1. Start Docker Desktop")
            print("  2. Run: docker-compose up -d neo4j")
            print("  3. Wait ~30 seconds for Neo4j to start")
            print("  4. Access Neo4j Browser: http://localhost:7474")
            print("  5. Login: neo4j / frauddetection123")
            print("\nOption 2: Install Neo4j Desktop")
            print("  1. Download from: https://neo4j.com/download/")
            print("  2. Create a new database")
            print("  3. Set password to: frauddetection123")
            print("  4. Start the database")
            print("  5. Update .env file with connection details")
            print("="*70 + "\n")
            return False
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()
            print("✓ Neo4j connection closed")
    
    def clear_database(self):
        """Clear all nodes and relationships"""
        print("Clearing existing data...")
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("✓ Database cleared")
    
    def create_constraints(self):
        """Create uniqueness constraints for better performance"""
        print("Creating constraints and indexes...")
        with self.driver.session() as session:
            # Constraints for uniqueness
            constraints = [
                "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Customer) REQUIRE c.customer_id IS UNIQUE",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Email) REQUIRE e.email IS UNIQUE",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Device) REQUIRE d.fingerprint IS UNIQUE",
                "CREATE INDEX IF NOT EXISTS FOR (c:Customer) ON (c.is_fraud)",
                "CREATE INDEX IF NOT EXISTS FOR (c:Customer) ON (c.fraud_risk_score)",
            ]
            
            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    pass  # Constraint may already exist
        
        print("✓ Constraints and indexes created")
    
    def load_customer_nodes(self):
        """Load Customer nodes with all attributes"""
        print("\nLoading Customer nodes...")
        
        # Load and merge all customer data
        apps_df = pd.read_csv(CSV_FILES['applications'])
        fraud_df = pd.read_csv(CSV_FILES['fraud_labels'])
        credit_df = pd.read_csv(CSV_FILES['credit_history'])
        identity_df = pd.read_csv(CSV_FILES['identity_risk'])
        breach_df = pd.read_csv(CSV_FILES['breach_data'])
        
        # Merge all data
        df = apps_df.merge(fraud_df, on='customer_id')
        df = df.merge(credit_df[['customer_id', 'credit_score', 'payment_history_score']], on='customer_id')
        df = df.merge(identity_df[['customer_id', 'credit_inquiries_90d']], on='customer_id')
        df = df.merge(breach_df[['customer_id', 'has_breach']], on='customer_id')
        
        # Create Customer nodes in batches
        batch_size = 500
        total = len(df)
        
        with self.driver.session() as session:
            for i in tqdm(range(0, total, batch_size), desc="Creating Customers"):
                batch = df.iloc[i:min(i+batch_size, total)]
                
                customers = []
                for _, row in batch.iterrows():
                    customers.append({
                        'customer_id': row['customer_id'],
                        'application_date': row['application_date'],
                        'application_amount': float(row['application_amount']),
                        'age': int(row['age']),
                        'income': float(row['income']),
                        'employment_length_years': int(row['employment_length_years']),
                        'state': row['state'],
                        'purpose': row['purpose'],
                        'is_fraud': bool(row['is_fraud']),
                        'fraud_confidence': float(row['fraud_confidence']),
                        'fraud_risk_score': float(row['fraud_risk_score']),
                        'fraud_reason': row['fraud_reason'],
                        'credit_score': int(row['credit_score']),
                        'payment_history_score': float(row['payment_history_score']),
                        'credit_inquiries_90d': int(row['credit_inquiries_90d']),
                        'has_breach': bool(row['has_breach'])
                    })
                
                session.run("""
                    UNWIND $customers AS cust
                    CREATE (c:Customer {
                        customer_id: cust.customer_id,
                        application_date: cust.application_date,
                        application_amount: cust.application_amount,
                        age: cust.age,
                        income: cust.income,
                        employment_length_years: cust.employment_length_years,
                        state: cust.state,
                        purpose: cust.purpose,
                        is_fraud: cust.is_fraud,
                        fraud_confidence: cust.fraud_confidence,
                        fraud_risk_score: cust.fraud_risk_score,
                        fraud_reason: cust.fraud_reason,
                        credit_score: cust.credit_score,
                        payment_history_score: cust.payment_history_score,
                        credit_inquiries_90d: cust.credit_inquiries_90d,
                        has_breach: cust.has_breach
                    })
                """, customers=customers)
        
        print(f"✓ Loaded {total:,} Customer nodes")
    
    def load_email_nodes(self):
        """Load Email nodes and create relationships"""
        print("\nLoading Email nodes and relationships...")
        
        email_df = pd.read_csv(CSV_FILES['email_risk'])
        
        # Get unique emails
        unique_emails = email_df.drop_duplicates(subset='email')
        
        batch_size = 500
        total_emails = len(unique_emails)
        
        # Create Email nodes
        with self.driver.session() as session:
            for i in tqdm(range(0, total_emails, batch_size), desc="Creating Emails"):
                batch = unique_emails.iloc[i:min(i+batch_size, total_emails)]
                
                emails = []
                for _, row in batch.iterrows():
                    emails.append({
                        'email': row['email'],
                        'email_risk_score': float(row['email_risk_score']),
                        'email_age_days': int(row['email_age_days']),
                        'domain_reputation_score': float(row['domain_reputation_score'])
                    })
                
                session.run("""
                    UNWIND $emails AS e
                    CREATE (email:Email {
                        email: e.email,
                        email_risk_score: e.email_risk_score,
                        email_age_days: e.email_age_days,
                        domain_reputation_score: e.domain_reputation_score
                    })
                """, emails=emails)
        
        print(f"✓ Loaded {total_emails:,} Email nodes")
        
        # Create HAS_EMAIL relationships
        print("Creating HAS_EMAIL relationships...")
        total_rels = len(email_df)
        
        with self.driver.session() as session:
            for i in tqdm(range(0, total_rels, batch_size), desc="Creating HAS_EMAIL"):
                batch = email_df.iloc[i:min(i+batch_size, total_rels)]
                
                relationships = []
                for _, row in batch.iterrows():
                    # Weight based on risk score (higher risk = higher weight)
                    weight = float(row['email_risk_score'])
                    relationships.append({
                        'customer_id': row['customer_id'],
                        'email': row['email'],
                        'weight': weight
                    })
                
                session.run("""
                    UNWIND $rels AS rel
                    MATCH (c:Customer {customer_id: rel.customer_id})
                    MATCH (e:Email {email: rel.email})
                    CREATE (c)-[:HAS_EMAIL {weight: rel.weight}]->(e)
                """, rels=relationships)
        
        print(f"✓ Created {total_rels:,} HAS_EMAIL relationships")
    
    def load_device_nodes(self):
        """Load Device nodes and create relationships"""
        print("\nLoading Device nodes and relationships...")
        
        device_df = pd.read_csv(CSV_FILES['device_risk'])
        
        # Get unique devices
        unique_devices = device_df.drop_duplicates(subset='device_fingerprint')
        
        batch_size = 500
        total_devices = len(unique_devices)
        
        # Create Device nodes
        with self.driver.session() as session:
            for i in tqdm(range(0, total_devices, batch_size), desc="Creating Devices"):
                batch = unique_devices.iloc[i:min(i+batch_size, total_devices)]
                
                devices = []
                for _, row in batch.iterrows():
                    devices.append({
                        'fingerprint': row['device_fingerprint'],
                        'device_type': row['device_type'],
                        'operating_system': row['operating_system'],
                        'browser': row['browser'],
                        'device_risk_score': float(row['device_risk_score']),
                        'device_trust_score': float(row['device_trust_score']),
                        'device_age_days': int(row['device_age_days'])
                    })
                
                session.run("""
                    UNWIND $devices AS d
                    CREATE (device:Device {
                        fingerprint: d.fingerprint,
                        device_type: d.device_type,
                        operating_system: d.operating_system,
                        browser: d.browser,
                        device_risk_score: d.device_risk_score,
                        device_trust_score: d.device_trust_score,
                        device_age_days: d.device_age_days
                    })
                """, devices=devices)
        
        print(f"✓ Loaded {total_devices:,} Device nodes")
        
        # Create USED_DEVICE relationships
        print("Creating USED_DEVICE relationships...")
        total_rels = len(device_df)
        
        with self.driver.session() as session:
            for i in tqdm(range(0, total_rels, batch_size), desc="Creating USED_DEVICE"):
                batch = device_df.iloc[i:min(i+batch_size, total_rels)]
                
                relationships = []
                for _, row in batch.iterrows():
                    # Weight based on risk score
                    weight = float(row['device_risk_score'])
                    relationships.append({
                        'customer_id': row['customer_id'],
                        'fingerprint': row['device_fingerprint'],
                        'weight': weight
                    })
                
                session.run("""
                    UNWIND $rels AS rel
                    MATCH (c:Customer {customer_id: rel.customer_id})
                    MATCH (d:Device {fingerprint: rel.fingerprint})
                    CREATE (c)-[:USED_DEVICE {weight: rel.weight}]->(d)
                """, rels=relationships)
        
        print(f"✓ Created {total_rels:,} USED_DEVICE relationships")
    
    def create_shared_entity_relationships(self):
        """Create SHARES_EMAIL and SHARES_DEVICE relationships between customers"""
        print("\nCreating fraud ring relationships (shared entities)...")
        
        with self.driver.session() as session:
            # Create SHARES_EMAIL relationships
            print("Creating SHARES_EMAIL relationships...")
            result = session.run("""
                MATCH (c1:Customer)-[:HAS_EMAIL]->(e:Email)<-[:HAS_EMAIL]-(c2:Customer)
                WHERE c1.customer_id < c2.customer_id
                WITH c1, c2, e, 
                     c1.fraud_risk_score + c2.fraud_risk_score + e.email_risk_score AS weight
                CREATE (c1)-[:SHARES_EMAIL {
                    shared_email: e.email,
                    weight: weight,
                    email_risk: e.email_risk_score
                }]->(c2)
                RETURN count(*) as count
            """)
            email_shares = result.single()['count']
            print(f"✓ Created {email_shares:,} SHARES_EMAIL relationships")
            
            # Create SHARES_DEVICE relationships
            print("Creating SHARES_DEVICE relationships...")
            result = session.run("""
                MATCH (c1:Customer)-[:USED_DEVICE]->(d:Device)<-[:USED_DEVICE]-(c2:Customer)
                WHERE c1.customer_id < c2.customer_id
                WITH c1, c2, d,
                     c1.fraud_risk_score + c2.fraud_risk_score + d.device_risk_score AS weight
                CREATE (c1)-[:SHARES_DEVICE {
                    shared_device: d.fingerprint,
                    weight: weight,
                    device_risk: d.device_risk_score
                }]->(c2)
                RETURN count(*) as count
            """)
            device_shares = result.single()['count']
            print(f"✓ Created {device_shares:,} SHARES_DEVICE relationships")
    
    def get_graph_statistics(self):
        """Get statistics about the loaded graph"""
        print("\n" + "="*70)
        print("GRAPH DATABASE STATISTICS")
        print("="*70)
        
        with self.driver.session() as session:
            # Node counts
            result = session.run("MATCH (c:Customer) RETURN count(c) as count")
            customer_count = result.single()['count']
            
            result = session.run("MATCH (e:Email) RETURN count(e) as count")
            email_count = result.single()['count']
            
            result = session.run("MATCH (d:Device) RETURN count(d) as count")
            device_count = result.single()['count']
            
            print(f"\nNode Counts:")
            print(f"  Customers: {customer_count:,}")
            print(f"  Emails: {email_count:,}")
            print(f"  Devices: {device_count:,}")
            print(f"  Total Nodes: {customer_count + email_count + device_count:,}")
            
            # Relationship counts
            result = session.run("MATCH ()-[r:HAS_EMAIL]->() RETURN count(r) as count")
            has_email = result.single()['count']
            
            result = session.run("MATCH ()-[r:USED_DEVICE]->() RETURN count(r) as count")
            used_device = result.single()['count']
            
            result = session.run("MATCH ()-[r:SHARES_EMAIL]->() RETURN count(r) as count")
            shares_email = result.single()['count']
            
            result = session.run("MATCH ()-[r:SHARES_DEVICE]->() RETURN count(r) as count")
            shares_device = result.single()['count']
            
            print(f"\nRelationship Counts:")
            print(f"  HAS_EMAIL: {has_email:,}")
            print(f"  USED_DEVICE: {used_device:,}")
            print(f"  SHARES_EMAIL (fraud rings): {shares_email:,}")
            print(f"  SHARES_DEVICE (fraud rings): {shares_device:,}")
            print(f"  Total Relationships: {has_email + used_device + shares_email + shares_device:,}")
            
            # Fraud statistics
            result = session.run("MATCH (c:Customer {is_fraud: true}) RETURN count(c) as count")
            fraud_count = result.single()['count']
            
            result = session.run("""
                MATCH (c:Customer {is_fraud: true})-[:SHARES_EMAIL]->()
                RETURN count(DISTINCT c) as count
            """)
            fraud_in_email_rings = result.single()['count']
            
            result = session.run("""
                MATCH (c:Customer {is_fraud: true})-[:SHARES_DEVICE]->()
                RETURN count(DISTINCT c) as count
            """)
            fraud_in_device_rings = result.single()['count']
            
            print(f"\nFraud Statistics:")
            print(f"  Fraudulent customers: {fraud_count:,} ({fraud_count/customer_count*100:.2f}%)")
            print(f"  Frauds in email rings: {fraud_in_email_rings:,} ({fraud_in_email_rings/fraud_count*100:.1f}% of frauds)")
            print(f"  Frauds in device rings: {fraud_in_device_rings:,} ({fraud_in_device_rings/fraud_count*100:.1f}% of frauds)")
            
            print("="*70 + "\n")

def main():
    """Main execution function"""
    loader = Neo4jGraphLoader()
    
    # Connect to Neo4j
    if not loader.connect():
        print("\n❌ Cannot proceed without Neo4j connection.")
        print("Please start Neo4j and try again.")
        return
    
    try:
        # Clear existing data
        response = input("\n⚠️  This will delete all existing data in Neo4j. Continue? (yes/no): ")
        if response.lower() != 'yes':
            print("Operation cancelled.")
            return
        
        loader.clear_database()
        
        # Create constraints
        loader.create_constraints()
        
        # Load nodes and relationships
        loader.load_customer_nodes()
        loader.load_email_nodes()
        loader.load_device_nodes()
        
        # Create fraud ring relationships
        loader.create_shared_entity_relationships()
        
        # Show statistics
        loader.get_graph_statistics()
        
        print("✅ Graph database loaded successfully!")
        print("\nNext steps:")
        print("1. Open Neo4j Browser: http://localhost:7474")
        print("2. Run example queries to explore fraud rings")
        print("3. Proceed to Module 12: Test Neo4j graph creation")
        
    except Exception as e:
        print(f"\n❌ Error loading graph: {e}")
        import traceback
        traceback.print_exc()
    finally:
        loader.close()

if __name__ == "__main__":
    main()
