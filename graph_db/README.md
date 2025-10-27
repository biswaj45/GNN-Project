# Neo4j Graph Database Setup

This guide explains how to set up and use Neo4j for the GNN Fraud Detection project.

## Prerequisites

You need ONE of the following:
1. **Docker Desktop** (recommended for this project)
2. **Neo4j Desktop** (alternative)

## Option 1: Setup with Docker (Recommended)

### Step 1: Start Docker Desktop
Make sure Docker Desktop is running on your system.

### Step 2: Start Neo4j Container
```powershell
docker-compose up -d neo4j
```

Wait about 30 seconds for Neo4j to fully start.

### Step 3: Verify Neo4j is Running
```powershell
docker-compose ps
```

You should see the `gnn-neo4j` container running.

### Step 4: Access Neo4j Browser
Open your browser and go to:
```
http://localhost:7474
```

Login credentials:
- **Username**: `neo4j`
- **Password**: `frauddetection123`

## Option 2: Setup with Neo4j Desktop

### Step 1: Download Neo4j Desktop
Download from: https://neo4j.com/download/

### Step 2: Create Database
1. Open Neo4j Desktop
2. Click "New" → "Create Project"
3. Click "Add" → "Local DBMS"
4. Set name: `FraudDetection`
5. Set password: `frauddetection123`
6. Click "Create"

### Step 3: Start Database
Click the "Start" button on your database.

### Step 4: Update Connection Settings
If using a different port, update `.env` file:
```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=frauddetection123
```

## Loading Data into Neo4j

### Load Graph Data
```powershell
python graph_db/load_to_neo4j.py
```

This will:
- ✓ Clear existing data (asks for confirmation)
- ✓ Create 10,000 Customer nodes
- ✓ Create 9,041 Email nodes
- ✓ Create 8,817 Device nodes
- ✓ Create relationships (HAS_EMAIL, USED_DEVICE)
- ✓ Create fraud ring relationships (SHARES_EMAIL, SHARES_DEVICE)
- ✓ Display graph statistics

Expected loading time: ~2-5 minutes

## Exploring the Graph

### Using Neo4j Browser
1. Go to http://localhost:7474
2. Run example queries from `graph_db/example_queries.py`

### Example Queries

**Find fraud rings via shared emails:**
```cypher
MATCH path = (c1:Customer {is_fraud: true})-[:SHARES_EMAIL]-(c2:Customer)
RETURN path
LIMIT 50
```

**Find largest fraud rings:**
```cypher
MATCH (e:Email)<-[:HAS_EMAIL]-(c:Customer)
WITH e, collect(c) as customers, count(c) as customer_count
WHERE customer_count > 1
WITH e, customers, customer_count,
     [c IN customers WHERE c.is_fraud = true] as fraud_customers
WHERE size(fraud_customers) > 0
RETURN e.email, customer_count, 
       size(fraud_customers) as fraud_count
ORDER BY fraud_count DESC
LIMIT 10
```

**Visualize connected fraudsters:**
```cypher
MATCH path = (c1:Customer {is_fraud: true})-[:SHARES_EMAIL|SHARES_DEVICE*1..2]-(c2:Customer)
RETURN path
LIMIT 100
```

## Graph Schema

### Nodes
- **Customer**: Application data, fraud labels, risk scores
- **Email**: Email addresses with risk scores
- **Device**: Device fingerprints with risk scores

### Relationships
- **HAS_EMAIL**: Customer → Email (with weight)
- **USED_DEVICE**: Customer → Device (with weight)
- **SHARES_EMAIL**: Customer → Customer (fraud ring indicator)
- **SHARES_DEVICE**: Customer → Customer (fraud ring indicator)

### Properties

**Customer Node:**
- `customer_id`, `application_date`, `application_amount`
- `age`, `income`, `employment_length_years`
- `is_fraud`, `fraud_confidence`, `fraud_risk_score`, `fraud_reason`
- `credit_score`, `payment_history_score`

**Email Node:**
- `email`, `email_risk_score`, `email_age_days`, `domain_reputation_score`

**Device Node:**
- `fingerprint`, `device_type`, `operating_system`, `browser`
- `device_risk_score`, `device_trust_score`, `device_age_days`

## Troubleshooting

### Neo4j won't start with Docker
```powershell
# Check Docker is running
docker ps

# View Neo4j logs
docker-compose logs neo4j

# Restart Neo4j
docker-compose restart neo4j
```

### Connection refused
- Wait 30-60 seconds after starting Neo4j
- Check if port 7687 is available
- Verify credentials in `.env` file

### Out of memory errors
Increase memory in `docker-compose.yml`:
```yaml
NEO4J_dbms_memory_heap_max__size=4G
NEO4J_dbms_memory_pagecache_size=2G
```

## Stopping Neo4j

```powershell
docker-compose down
```

To remove all data:
```powershell
docker-compose down -v
```

## Next Steps

After loading data into Neo4j:
1. Explore fraud rings with example queries
2. Run `graph_db/test_graph.py` to validate graph structure
3. Proceed to GNN model training
