"""
Module 13: Graph Data Extractor for PyTorch Geometric
Extracts graph from Neo4j and converts to PyG Data format
"""

import torch
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from torch_geometric.data import Data
import pickle
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, MODELS_DIR

class GraphExtractor:
    """Extract graph data from Neo4j for PyTorch Geometric"""
    
    def __init__(self):
        """Initialize Neo4j connection"""
        print("Connecting to Neo4j...")
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        print("✓ Connected")
        
    def close(self):
        """Close connection"""
        self.driver.close()
    
    def extract_graph_data(self):
        """
        Extract complete graph from Neo4j
        Returns PyG Data object with node features, edges, labels
        """
        print("\nExtracting graph data from Neo4j...")
        
        with self.driver.session() as session:
            # 1. Extract all customers with features
            print("  1/4: Extracting customer nodes and features...")
            query_nodes = """
            MATCH (c:Customer)
            RETURN c.customer_id AS customer_id,
                   c.application_amount AS app_amount,
                   c.age AS age,
                   c.income AS income,
                   c.employment_length_years AS employment_length,
                   c.credit_score AS credit_score,
                   c.payment_history_score AS payment_history,
                   c.credit_inquiries_90d AS credit_inquiries,
                   c.has_breach AS has_breach,
                   c.fraud_risk_score AS fraud_risk,
                   c.is_fraud AS is_fraud
            ORDER BY c.customer_id
            """
            
            result = session.run(query_nodes)
            nodes_data = []
            customer_ids = []
            labels = []
            
            for record in result:
                customer_ids.append(record['customer_id'])
                labels.append(1 if record['is_fraud'] else 0)
                
                # Node features (normalize some values)
                features = [
                    record['app_amount'] / 100000.0,  # Normalize amount
                    record['age'] / 100.0,  # Normalize age
                    record['income'] / 500000.0,  # Normalize income
                    record['employment_length'] / 50.0,  # Normalize employment
                    record['credit_score'] / 850.0,  # Normalize credit score
                    record['payment_history'] / 100.0,  # Payment history score (0-100)
                    record['credit_inquiries'] / 20.0,  # Normalize inquiries (max ~20)
                    1.0 if record['has_breach'] else 0.0,  # Binary breach flag
                    record['fraud_risk'],  # Already 0-1
                ]
                nodes_data.append(features)
            
            num_nodes = len(customer_ids)
            print(f"     ✓ Extracted {num_nodes:,} customer nodes")
            
            # Create mapping from customer_id to node index
            customer_to_idx = {cid: idx for idx, cid in enumerate(customer_ids)}
            
            # 2. Extract email risk features
            print("  2/4: Extracting email features...")
            query_email = """
            MATCH (c:Customer)-[r:HAS_EMAIL]->(e:Email)
            RETURN c.customer_id AS customer_id,
                   e.email_risk_score AS email_risk,
                   e.email_age_days AS email_age,
                   e.domain_reputation_score AS domain_rep
            ORDER BY c.customer_id
            """
            
            result = session.run(query_email)
            email_features = {}
            for record in result:
                cid = record['customer_id']
                # Handle None values
                email_age = record['email_age'] if record['email_age'] is not None else 0.0
                email_features[cid] = [
                    record['email_risk'] if record['email_risk'] is not None else 0.5,
                    email_age / 3650.0,  # Normalize to ~10 years max
                    record['domain_rep'] if record['domain_rep'] is not None else 0.5
                ]
            
            # Add email features to nodes
            for idx, cid in enumerate(customer_ids):
                if cid in email_features:
                    nodes_data[idx].extend(email_features[cid])
                else:
                    nodes_data[idx].extend([0.0, 0.0, 0.0])
            
            print(f"     ✓ Added email features")
            
            # 3. Extract device risk features
            print("  3/4: Extracting device features...")
            query_device = """
            MATCH (c:Customer)-[r:USED_DEVICE]->(d:Device)
            RETURN c.customer_id AS customer_id,
                   d.device_risk_score AS device_risk,
                   d.device_trust_score AS device_trust,
                   d.device_age_days AS device_age
            ORDER BY c.customer_id
            """
            
            result = session.run(query_device)
            device_features = {}
            for record in result:
                cid = record['customer_id']
                # Handle None values
                device_age = record['device_age'] if record['device_age'] is not None else 0.0
                device_features[cid] = [
                    record['device_risk'] if record['device_risk'] is not None else 0.5,
                    record['device_trust'] if record['device_trust'] is not None else 0.5,
                    device_age / 2555.0  # Normalize to ~7 years max
                ]
            
            # Add device features to nodes
            for idx, cid in enumerate(customer_ids):
                if cid in device_features:
                    nodes_data[idx].extend(device_features[cid])
                else:
                    nodes_data[idx].extend([0.0, 0.0, 0.0])
            
            print(f"     ✓ Added device features")
            
            # 4. Extract edges (both sharing relationships and direct connections)
            print("  4/4: Extracting edges...")
            
            # Extract SHARES_EMAIL edges
            query_email_edges = """
            MATCH (c1:Customer)-[r:SHARES_EMAIL]->(c2:Customer)
            RETURN c1.customer_id AS source,
                   c2.customer_id AS target,
                   r.shared_email_risk AS email_risk
            """
            
            result = session.run(query_email_edges)
            email_edges = []
            email_weights = []
            
            for record in result:
                src_id = record['source']
                tgt_id = record['target']
                
                if src_id in customer_to_idx and tgt_id in customer_to_idx:
                    src_idx = customer_to_idx[src_id]
                    tgt_idx = customer_to_idx[tgt_id]
                    
                    # Add bidirectional edges
                    email_edges.append([src_idx, tgt_idx])
                    email_edges.append([tgt_idx, src_idx])
                    
                    # Weight based on risk
                    weight = record['email_risk'] if record['email_risk'] is not None else 0.5
                    email_weights.append(weight)
                    email_weights.append(weight)
            
            print(f"     ✓ Extracted {len(email_edges):,} SHARES_EMAIL edges")
            
            # Extract SHARES_DEVICE edges
            query_device_edges = """
            MATCH (c1:Customer)-[r:SHARES_DEVICE]->(c2:Customer)
            RETURN c1.customer_id AS source,
                   c2.customer_id AS target,
                   r.shared_device_risk AS device_risk
            """
            
            result = session.run(query_device_edges)
            device_edges = []
            device_weights = []
            
            for record in result:
                src_id = record['source']
                tgt_id = record['target']
                
                if src_id in customer_to_idx and tgt_id in customer_to_idx:
                    src_idx = customer_to_idx[src_id]
                    tgt_idx = customer_to_idx[tgt_id]
                    
                    # Add bidirectional edges
                    device_edges.append([src_idx, tgt_idx])
                    device_edges.append([tgt_idx, src_idx])
                    
                    # Weight based on risk
                    weight = record['device_risk'] if record['device_risk'] is not None else 0.5
                    device_weights.append(weight)
                    device_weights.append(weight)
            
            print(f"     ✓ Extracted {len(device_edges):,} SHARES_DEVICE edges")
            
        # Combine all edges
        all_edges = email_edges + device_edges
        all_weights = email_weights + device_weights
        
        if len(all_edges) == 0:
            print("     ⚠️  Warning: No edges found!")
            # Create empty edge index
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_weights = torch.empty(0, dtype=torch.float)
        else:
            # Convert to tensors
            edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
            edge_weights = torch.tensor(all_weights, dtype=torch.float)
        
        # Convert node features and labels to tensors
        x = torch.tensor(nodes_data, dtype=torch.float)
        y = torch.tensor(labels, dtype=torch.long)
        
        # Create PyG Data object
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_weights.unsqueeze(1),
            y=y,
            num_nodes=num_nodes
        )
        
        # Add customer IDs for reference
        data.customer_ids = customer_ids
        
        print(f"\n✓ Graph extraction complete!")
        print(f"  Nodes: {data.num_nodes:,}")
        print(f"  Edges: {data.edge_index.shape[1]:,}")
        print(f"  Features per node: {data.x.shape[1]}")
        print(f"  Fraud labels: {y.sum().item():,} ({y.sum().item()/len(y)*100:.2f}%)")
        
        return data
    
    def save_graph(self, data, filename='graph_data.pt'):
        """Save extracted graph data"""
        output_path = MODELS_DIR / filename
        torch.save(data, output_path)
        print(f"\n✓ Graph data saved to: {output_path}")
        
        # Also save customer ID mapping
        mapping_path = MODELS_DIR / 'customer_id_mapping.pkl'
        with open(mapping_path, 'wb') as f:
            pickle.dump(data.customer_ids, f)
        print(f"✓ Customer ID mapping saved to: {mapping_path}")
        
        return output_path

def main():
    """Main execution"""
    extractor = GraphExtractor()
    
    try:
        # Extract graph
        data = extractor.extract_graph_data()
        
        # Display statistics
        print("\n" + "="*60)
        print("PYTORCH GEOMETRIC GRAPH DATA")
        print("="*60)
        print(f"Data object: {data}")
        print(f"\nShape details:")
        print(f"  x (node features): {data.x.shape}")
        print(f"  edge_index: {data.edge_index.shape}")
        print(f"  edge_attr (weights): {data.edge_attr.shape}")
        print(f"  y (labels): {data.y.shape}")
        print(f"\nFeature statistics:")
        print(f"  Mean: {data.x.mean(dim=0)}")
        print(f"  Std:  {data.x.std(dim=0)}")
        print(f"\nEdge weight statistics:")
        if data.edge_attr.shape[0] > 0:
            print(f"  Min: {data.edge_attr.min().item():.6f}")
            print(f"  Max: {data.edge_attr.max().item():.6f}")
            print(f"  Mean: {data.edge_attr.mean().item():.6f}")
        print("="*60)
        
        # Save graph
        extractor.save_graph(data)
        
        print("\n✓ Ready for GNN model training!")
        
    finally:
        extractor.close()

if __name__ == "__main__":
    main()
