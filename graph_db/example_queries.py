"""
Example Cypher Queries for Neo4j Fraud Detection Graph
Run these in Neo4j Browser (http://localhost:7474) to explore the graph
"""

# ============================================================================
# BASIC QUERIES
# ============================================================================

# 1. Count all nodes by type
"""
MATCH (n)
RETURN labels(n) as NodeType, count(n) as Count
ORDER BY Count DESC
"""

# 2. Sample fraud and legitimate customers
"""
MATCH (c:Customer)
RETURN c.customer_id, c.is_fraud, c.fraud_risk_score, c.credit_score
ORDER BY c.fraud_risk_score DESC
LIMIT 10
"""

# 3. Find all fraud cases
"""
MATCH (c:Customer {is_fraud: true})
RETURN c.customer_id, c.fraud_reason, c.fraud_confidence, c.fraud_risk_score
ORDER BY c.fraud_confidence DESC
LIMIT 20
"""

# ============================================================================
# FRAUD RING DETECTION
# ============================================================================

# 4. Find customers sharing emails (potential fraud rings)
"""
MATCH (c1:Customer)-[:SHARES_EMAIL]->(c2:Customer)
WHERE c1.is_fraud = true OR c2.is_fraud = true
RETURN c1.customer_id, c1.is_fraud, 
       c2.customer_id, c2.is_fraud
LIMIT 20
"""

# 5. Visualize fraud rings via shared emails
"""
MATCH path = (c1:Customer {is_fraud: true})-[:SHARES_EMAIL]-(c2:Customer)
RETURN path
LIMIT 50
"""

# 6. Find customers sharing devices (potential fraud rings)
"""
MATCH (c1:Customer)-[:SHARES_DEVICE]->(c2:Customer)
WHERE c1.is_fraud = true OR c2.is_fraud = true
RETURN c1.customer_id, c1.is_fraud,
       c2.customer_id, c2.is_fraud
LIMIT 20
"""

# 7. Visualize fraud rings via shared devices
"""
MATCH path = (c1:Customer {is_fraud: true})-[:SHARES_DEVICE]-(c2:Customer)
RETURN path
LIMIT 50
"""

# 8. Find the largest fraud rings (by shared email)
"""
MATCH (e:Email)<-[:HAS_EMAIL]-(c:Customer)
WITH e, collect(c) as customers, count(c) as customer_count
WHERE customer_count > 1
WITH e, customers, customer_count,
     [c IN customers WHERE c.is_fraud = true] as fraud_customers
WHERE size(fraud_customers) > 0
RETURN e.email, customer_count, 
       size(fraud_customers) as fraud_count,
       [c IN customers | c.customer_id] as all_customers,
       [c IN fraud_customers | c.customer_id] as fraudsters
ORDER BY fraud_count DESC, customer_count DESC
LIMIT 10
"""

# 9. Find customers connected to multiple fraudsters
"""
MATCH (c:Customer)-[:SHARES_EMAIL|SHARES_DEVICE]-(fraudster:Customer {is_fraud: true})
WHERE c.is_fraud = false
WITH c, count(DISTINCT fraudster) as connected_frauds
WHERE connected_frauds >= 2
RETURN c.customer_id, c.fraud_risk_score, connected_frauds,
       c.credit_score, c.fraud_reason
ORDER BY connected_frauds DESC, c.fraud_risk_score DESC
LIMIT 20
"""

# ============================================================================
# RISK ANALYSIS
# ============================================================================

# 10. High-risk emails (used by multiple customers)
"""
MATCH (e:Email)<-[:HAS_EMAIL]-(c:Customer)
WITH e, count(c) as usage_count, 
     collect(c.is_fraud) as fraud_flags
WHERE usage_count > 1
RETURN e.email, e.email_risk_score, usage_count,
       size([f IN fraud_flags WHERE f = true]) as fraud_count,
       size([f IN fraud_flags WHERE f = true]) * 100.0 / usage_count as fraud_rate
ORDER BY fraud_count DESC, usage_count DESC
LIMIT 20
"""

# 11. High-risk devices (used by multiple customers)
"""
MATCH (d:Device)<-[:USED_DEVICE]-(c:Customer)
WITH d, count(c) as usage_count,
     collect(c.is_fraud) as fraud_flags
WHERE usage_count > 1
RETURN d.fingerprint, d.device_type, d.device_risk_score, usage_count,
       size([f IN fraud_flags WHERE f = true]) as fraud_count,
       size([f IN fraud_flags WHERE f = true]) * 100.0 / usage_count as fraud_rate
ORDER BY fraud_count DESC, usage_count DESC
LIMIT 20
"""

# 12. Customers with highest fraud risk scores (not yet labeled as fraud)
"""
MATCH (c:Customer {is_fraud: false})
RETURN c.customer_id, c.fraud_risk_score, c.credit_score,
       c.credit_inquiries_90d, c.fraud_reason
ORDER BY c.fraud_risk_score DESC
LIMIT 20
"""

# ============================================================================
# NETWORK ANALYSIS
# ============================================================================

# 13. Find clusters/communities of connected customers
"""
MATCH path = (c1:Customer)-[:SHARES_EMAIL|SHARES_DEVICE*1..2]-(c2:Customer)
WHERE c1.is_fraud = true
WITH collect(DISTINCT c1) + collect(DISTINCT c2) as cluster
WHERE size(cluster) >= 3
RETURN size(cluster) as cluster_size,
       size([c IN cluster WHERE c.is_fraud = true]) as fraud_count,
       [c IN cluster | c.customer_id] as members
ORDER BY fraud_count DESC
LIMIT 10
"""

# 14. Find shortest path between two customers
"""
MATCH path = shortestPath(
  (c1:Customer {customer_id: 'CUST_000001'})-[:SHARES_EMAIL|SHARES_DEVICE*..5]-(c2:Customer {customer_id: 'CUST_001000'})
)
RETURN path
"""

# 15. Degree centrality - most connected customers
"""
MATCH (c:Customer)-[r:SHARES_EMAIL|SHARES_DEVICE]-()
WITH c, count(r) as connections
WHERE connections > 0
RETURN c.customer_id, c.is_fraud, c.fraud_risk_score, connections
ORDER BY connections DESC
LIMIT 20
"""

# ============================================================================
# PATTERN MATCHING
# ============================================================================

# 16. Find triangles (3 customers all connected)
"""
MATCH (c1:Customer)-[:SHARES_EMAIL|SHARES_DEVICE]-(c2:Customer)-[:SHARES_EMAIL|SHARES_DEVICE]-(c3:Customer)-[:SHARES_EMAIL|SHARES_DEVICE]-(c1)
WHERE c1.customer_id < c2.customer_id AND c2.customer_id < c3.customer_id
RETURN c1.customer_id, c1.is_fraud,
       c2.customer_id, c2.is_fraud,
       c3.customer_id, c3.is_fraud
LIMIT 10
"""

# 17. Suspicious patterns: legitimate customer sharing email AND device with fraudster
"""
MATCH (legit:Customer {is_fraud: false})-[:SHARES_EMAIL]-(fraud:Customer {is_fraud: true})
MATCH (legit)-[:SHARES_DEVICE]-(fraud)
RETURN legit.customer_id, legit.fraud_risk_score,
       fraud.customer_id, fraud.fraud_reason
LIMIT 20
"""

# 18. Find customers with same application characteristics as fraudsters
"""
MATCH (fraud:Customer {is_fraud: true})
MATCH (suspicious:Customer {is_fraud: false})
WHERE suspicious.purpose = fraud.purpose
  AND suspicious.credit_score < fraud.credit_score + 50
  AND suspicious.credit_score > fraud.credit_score - 50
  AND suspicious.fraud_risk_score > 0.15
RETURN suspicious.customer_id, suspicious.fraud_risk_score,
       suspicious.credit_score, suspicious.purpose,
       fraud.customer_id as similar_to_fraud
LIMIT 20
"""

# ============================================================================
# AGGREGATION & STATISTICS
# ============================================================================

# 19. Fraud rate by state
"""
MATCH (c:Customer)
WITH c.state as state,
     count(c) as total,
     sum(CASE WHEN c.is_fraud THEN 1 ELSE 0 END) as fraud_count
RETURN state, total, fraud_count,
       fraud_count * 100.0 / total as fraud_rate
ORDER BY fraud_rate DESC
LIMIT 20
"""

# 20. Fraud rate by application purpose
"""
MATCH (c:Customer)
WITH c.purpose as purpose,
     count(c) as total,
     sum(CASE WHEN c.is_fraud THEN 1 ELSE 0 END) as fraud_count
RETURN purpose, total, fraud_count,
       fraud_count * 100.0 / total as fraud_rate
ORDER BY fraud_rate DESC
"""

# 21. Average fraud risk score for customers in fraud rings vs not
"""
MATCH (in_ring:Customer)-[:SHARES_EMAIL|SHARES_DEVICE]-()
WITH DISTINCT in_ring
WITH avg(in_ring.fraud_risk_score) as avg_in_ring

MATCH (not_in_ring:Customer)
WHERE NOT (not_in_ring)-[:SHARES_EMAIL|SHARES_DEVICE]-()
WITH avg_in_ring, avg(not_in_ring.fraud_risk_score) as avg_not_in_ring

RETURN avg_in_ring, avg_not_in_ring,
       (avg_in_ring - avg_not_in_ring) as difference
"""

print("Copy any of these queries to Neo4j Browser to explore the fraud detection graph!")
print("Access Neo4j Browser at: http://localhost:7474")
print("Login: neo4j / frauddetection123")
