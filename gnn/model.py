"""
Module 14: GraphSAGE GNN Model for Fraud Detection
Implements graph neural network with edge weight learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data


class EdgeWeightLearner(nn.Module):
    """
    Learnable edge weight module
    Refines initial edge weights based on node features
    """
    def __init__(self, node_features, hidden_dim=32):
        super(EdgeWeightLearner, self).__init__()
        # Two-layer MLP for edge weight refinement
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_features * 2 + 1, hidden_dim),  # concat source + target + initial weight
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output weight in [0, 1]
        )
    
    def forward(self, x, edge_index, edge_attr):
        """
        Learn edge weights from node features
        Args:
            x: Node features [num_nodes, num_features]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Initial edge weights [num_edges, 1]
        Returns:
            refined_weights: Learned edge weights [num_edges, 1]
        """
        row, col = edge_index
        
        # Concatenate source node, target node, and initial weight
        edge_features = torch.cat([
            x[row],  # Source node features
            x[col],  # Target node features
            edge_attr  # Initial edge weight
        ], dim=1)
        
        # Learn refined weights
        refined_weights = self.edge_mlp(edge_features)
        
        return refined_weights


class GraphSAGEFraudDetector(nn.Module):
    """
    GAT-based fraud detection model (Graph Attention Network)
    Uses attention mechanism with learned edge weights
    """
    def __init__(
        self,
        num_features,
        hidden_channels=128,
        num_layers=3,
        dropout=0.3,
        learn_edge_weights=True,
        num_heads=4
    ):
        super(GraphSAGEFraudDetector, self).__init__()
        
        self.num_features = num_features
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.learn_edge_weights = learn_edge_weights
        self.num_heads = num_heads
        
        # Edge weight learner (optional)
        if self.learn_edge_weights:
            self.edge_weight_learner = EdgeWeightLearner(
                node_features=num_features,
                hidden_dim=64
            )
        
        # GAT layers (can handle edge attributes)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # Input layer
        self.convs.append(GATConv(num_features, hidden_channels // num_heads, heads=num_heads, dropout=dropout))
        self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels // num_heads, heads=num_heads, dropout=dropout))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer (single head)
        self.convs.append(GATConv(hidden_channels, hidden_channels, heads=1, dropout=dropout))
        self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Classification head (single output for BCEWithLogitsLoss)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, hidden_channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 4, 1)  # Single logit for binary classification with BCEWithLogitsLoss
        )
        
        # Attention weights for layer aggregation
        self.layer_attention = nn.Parameter(torch.ones(num_layers))
    
    def forward(self, x, edge_index, edge_attr=None, return_embeddings=False):
        """
        Forward pass
        Args:
            x: Node features [num_nodes, num_features]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Edge weights [num_edges, 1] (optional)
            return_embeddings: If True, return node embeddings instead of predictions
        Returns:
            logits: Class predictions [num_nodes, 1] or embeddings [num_nodes, hidden_channels]
        """
        # Learn edge weights if enabled
        if self.learn_edge_weights and edge_attr is not None:
            edge_weights = self.edge_weight_learner(x, edge_index, edge_attr)
            edge_weights = edge_weights.squeeze()  # [num_edges]
        elif edge_attr is not None:
            edge_weights = edge_attr.squeeze()  # Use provided weights
        else:
            edge_weights = None
        
        # Store layer outputs for skip connections
        layer_outputs = []
        
        # GAT layers with edge weight modulation
        for i, (conv, batch_norm) in enumerate(zip(self.convs, self.batch_norms)):
            # GATConv can use edge_attr for edge features
            if edge_weights is not None:
                x = conv(x, edge_index, edge_attr=edge_weights.unsqueeze(1) if edge_weights.dim() == 1 else edge_weights)
            else:
                x = conv(x, edge_index)
            x = batch_norm(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outputs.append(x)
        
        # Weighted aggregation of layer outputs (attention mechanism)
        attention_weights = F.softmax(self.layer_attention, dim=0)
        x = sum(w * layer_out for w, layer_out in zip(attention_weights, layer_outputs))
        
        # Return embeddings if requested (useful for visualization)
        if return_embeddings:
            return x
        
        # Classification
        logits = self.classifier(x)
        
        return logits
    
    def get_edge_weights(self, x, edge_index, edge_attr):
        """
        Get learned edge weights
        Useful for analyzing which connections are most important
        """
        if self.learn_edge_weights and edge_attr is not None:
            with torch.no_grad():
                edge_weights = self.edge_weight_learner(x, edge_index, edge_attr)
            return edge_weights.squeeze()
        elif edge_attr is not None:
            return edge_attr.squeeze()
        else:
            return None


class FraudDetectionLoss(nn.Module):
    """
    Custom loss function for fraud detection using BCEWithLogitsLoss with pos_weight
    Combines BCE loss with class balancing via pos_weight and edge regularization
    """
    def __init__(self, pos_weight=65.0, edge_reg_weight=0.01):
        """
        Args:
            pos_weight: Weight for positive (fraud) class to handle imbalance
                       Should be ratio of negatives to positives (e.g., 9850/150 ≈ 65 for 1.5% fraud)
            edge_reg_weight: Regularization weight for edge weights
        """
        super(FraudDetectionLoss, self).__init__()
        self.pos_weight = torch.tensor([pos_weight])
        self.edge_reg_weight = edge_reg_weight
        
        # BCE with logits loss (includes sigmoid, numerically stable)
        # pos_weight will be set in forward() to ensure correct device
        self.bce_loss = None
    
    def forward(self, logits, labels, edge_weights=None):
        """
        Compute combined loss
        Args:
            logits: Model predictions [num_nodes, 1] (raw logits before sigmoid)
            labels: True labels [num_nodes] (0 or 1)
            edge_weights: Learned edge weights (optional)
        Returns:
            loss: Combined loss value
            loss_dict: Dictionary with loss components
        """
        # Initialize BCE loss with pos_weight on correct device (first time)
        if self.bce_loss is None:
            self.bce_loss = nn.BCEWithLogitsLoss(
                pos_weight=self.pos_weight.to(logits.device)
            )
        
        # Convert labels to float for BCE loss
        labels_float = labels.float().unsqueeze(1)
        
        # Classification loss
        classification_loss = self.bce_loss(logits, labels_float)
        
        # Edge regularization (encourage sparse edge weights)
        if edge_weights is not None and self.edge_reg_weight > 0:
            edge_reg = self.edge_reg_weight * torch.mean(edge_weights)
        else:
            edge_reg = 0.0
        
        # Combined loss
        total_loss = classification_loss + edge_reg
        
        loss_dict = {
            'total': total_loss.item(),
            'classification': classification_loss.item(),
            'edge_reg': edge_reg.item() if isinstance(edge_reg, torch.Tensor) else edge_reg
        }
        
        return total_loss, loss_dict


def create_fraud_detection_model(
    num_features,
    hidden_channels=128,
    num_layers=3,
    dropout=0.3,
    learn_edge_weights=True,
    num_heads=4,
    device='cpu'
):
    """
    Factory function to create fraud detection model
    """
    model = GraphSAGEFraudDetector(
        num_features=num_features,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
        learn_edge_weights=learn_edge_weights,
        num_heads=num_heads
    )
    
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*60}")
    print("GAT FRAUD DETECTION MODEL (Graph Attention Network)")
    print(f"{'='*60}")
    print(f"Architecture: GAT with {num_layers} layers")
    print(f"Input features: {num_features}")
    print(f"Hidden channels: {hidden_channels}")
    print(f"Attention heads: 4")
    print(f"Dropout: {dropout}")
    print(f"Edge weight learning: {learn_edge_weights}")
    print(f"Device: {device}")
    print(f"\nParameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"{'='*60}\n")
    
    return model


def test_model():
    """Test the model with sample data"""
    print("Testing GAT Fraud Detection Model...")
    
    # Create synthetic test data
    num_nodes = 100
    num_features = 15
    num_edges = 200
    
    x = torch.randn(num_nodes, num_features)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_attr = torch.rand(num_edges, 1)
    y = torch.randint(0, 2, (num_nodes,))
    
    # Create model
    model = create_fraud_detection_model(
        num_features=num_features,
        hidden_channels=64,
        num_layers=3,
        dropout=0.3,
        learn_edge_weights=True,
        num_heads=4,
        device='cpu'
    )
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_attr)
        embeddings = model(x, edge_index, edge_attr, return_embeddings=True)
        edge_weights = model.get_edge_weights(x, edge_index, edge_attr)
    
    print("✓ Forward pass successful!")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Embeddings shape: {embeddings.shape}")
    print(f"  Edge weights shape: {edge_weights.shape}")
    
    # Test loss function
    loss_fn = FraudDetectionLoss(pos_weight=65.0)
    loss, loss_dict = loss_fn(logits, y, edge_weights)
    
    print(f"\n✓ Loss computation successful!")
    print(f"  Total loss: {loss_dict['total']:.4f}")
    print(f"  Classification loss: {loss_dict['classification']:.4f}")
    print(f"  Edge regularization: {loss_dict['edge_reg']:.4f}")
    
    print("\n✓ Model test completed successfully!")


if __name__ == "__main__":
    test_model()
