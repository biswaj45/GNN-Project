# GNN Fraud Detection System

A comprehensive fraud detection system using Graph Neural Networks (GNN) that integrates multiple risk signals including email, device, identity, breach data, and credit history to predict fraudulent applications.

## 🎯 Project Overview

This system:
- Generates synthetic data for 10,000 customer applications with multiple risk factors
- Creates a graph database in Neo4j with entities and weighted relationships
- Identifies fraud patterns (early defaults, identity mismatches) with ~1.5% fraud rate
- Trains a Graph Neural Network using PyTorch Geometric
- Detects fraud rings through shared entities (email, device, identity)
- Provides a deployable API for real-time fraud detection

## 📊 Data Sources

1. **Application Data**: Customer demographics, loan amounts, income
2. **Email Risk**: Risk scores, email age, domain reputation
3. **Device Risk**: Device fingerprints, risk scores, device sharing patterns
4. **Identity Risk**: SSN verification, address/phone matching, identity mismatches
5. **Breach Data**: Compromised credentials, breach severity, recency
6. **Credit History**: Credit scores, payment history, default patterns

## 🏗️ Architecture

```
Customer Applications
    ├── Email Risk (shared emails = potential fraud rings)
    ├── Device Risk (shared devices = potential fraud rings)
    ├── Identity Risk (mismatches = fraud signals)
    ├── Breach Data (compromised data = elevated risk)
    └── Credit History (early defaults = fraud labels)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Docker & Docker Compose
- 8GB RAM minimum

### Installation

1. Clone the repository:
```bash
git clone https://github.com/biswaj45/GNN-Project.git
cd GNN-Project
```

2. Create environment file:
```bash
copy .env.example .env
```

3. Install Python dependencies:
```bash
pip install -r requirements.txt
```

4. Start Neo4j with Docker:
```bash
docker-compose up -d neo4j
```

### Usage

#### Step 1: Generate Synthetic Data
```bash
python data_generation/01_applications.py
python data_generation/02_email_risk.py
python data_generation/03_device_risk.py
python data_generation/04_identity_risk.py
python data_generation/05_breach_data.py
python data_generation/06_credit_history.py
python data_generation/07_fraud_labels.py
```

#### Step 2: Load Data into Neo4j
```bash
python graph_db/load_to_neo4j.py
```

#### Step 3: Train GNN Model
```bash
python gnn/train.py
```

#### Step 4: Evaluate Model
```bash
python gnn/evaluate.py
```

#### Step 5: Start API (Optional)
```bash
python api/main.py
```

## 🎓 Fraud Detection Logic

**Fraud Labels Generated From:**
1. **Early Defaults**: 2+ defaults in first 90 days
2. **Severe Defaults**: 3+ defaults in first 180 days
3. **Identity Mismatches**: SSN, address, or phone verification failures

**Target Fraud Rate**: 1.5% of applications

## 🧠 GNN Model

- **Architecture**: GraphSAGE / GAT (Graph Attention Network)
- **Edge Weights**: Optimized during training
- **Features**: Multi-source risk signals aggregated through graph structure
- **Task**: Binary classification (fraud vs. legitimate)

## 📁 Project Structure

```
GNN-Project/
├── data_generation/     # Synthetic data generation scripts
├── graph_db/           # Neo4j database management
├── gnn/                # GNN model, training, evaluation
├── api/                # FastAPI fraud detection service
├── visualization/      # Graph and result visualization
├── config/             # Configuration management
├── data/               # Generated CSV files
├── models/             # Trained model checkpoints
├── docker-compose.yml  # Docker orchestration
└── requirements.txt    # Python dependencies
```

## 🐳 Docker Deployment

Build and deploy the complete system:
```bash
docker-compose up --build
```

Access:
- Neo4j Browser: http://localhost:7474
- Fraud Detection API: http://localhost:8000
- API Documentation: http://localhost:8000/docs

## 📈 Performance Metrics

- Precision
- Recall
- F1 Score
- AUC-ROC
- Fraud Ring Detection Rate

## 🔒 Security Note

This project uses synthetic data for demonstration purposes. In production:
- Use proper authentication and authorization
- Encrypt sensitive data
- Follow data privacy regulations (GDPR, CCPA)
- Implement rate limiting and monitoring

## 📝 License

MIT License

## 👤 Author

biswaj45

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

---

**Status**: 🚧 In Development

Project initialized on October 27, 2025.
