"""
Module 15: GNN Training Loop for Fraud Detection
Handles train/val/test split, class imbalance, and model optimization
"""

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import MODELS_DIR, TRAIN_VAL_TEST_SPLIT
from gnn.model import create_fraud_detection_model, FraudDetectionLoss


class FraudDetectionTrainer:
    """Trainer for fraud detection GNN model"""
    
    def __init__(
        self,
        model,
        data,
        device='cpu',
        pos_weight=65.0,
        edge_reg_weight=0.01,
        learning_rate=0.001,
        weight_decay=5e-4
    ):
        """
        Initialize trainer
        Args:
            model: GNN model instance
            data: PyG Data object with graph
            device: 'cpu' or 'cuda'
            pos_weight: Weight for positive (fraud) class in BCE loss
            edge_reg_weight: Regularization weight for edge weights
            learning_rate: Initial learning rate
            weight_decay: L2 regularization
        """
        self.model = model.to(device)
        self.data = data.to(device)
        self.device = device
        
        # Loss function
        self.criterion = FraudDetectionLoss(
            pos_weight=pos_weight,
            edge_reg_weight=edge_reg_weight
        ).to(device)
        
        # Optimizer
        self.optimizer = Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=10,
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': [],
            'learning_rate': []
        }
        
        # Best model tracking
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        
    def create_splits(self, train_ratio=0.70, val_ratio=0.15, seed=42):
        """
        Create train/val/test splits
        Args:
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            seed: Random seed for reproducibility
        Returns:
            train_mask, val_mask, test_mask
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        num_nodes = self.data.num_nodes
        indices = torch.randperm(num_nodes)
        
        train_size = int(train_ratio * num_nodes)
        val_size = int(val_ratio * num_nodes)
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[indices[:train_size]] = True
        val_mask[indices[train_size:train_size + val_size]] = True
        test_mask[indices[train_size + val_size:]] = True
        
        # Add masks to data
        self.data.train_mask = train_mask.to(self.device)
        self.data.val_mask = val_mask.to(self.device)
        self.data.test_mask = test_mask.to(self.device)
        
        # Print split statistics
        train_fraud = self.data.y[train_mask].sum().item()
        val_fraud = self.data.y[val_mask].sum().item()
        test_fraud = self.data.y[test_mask].sum().item()
        
        print(f"\n{'='*60}")
        print("DATASET SPLITS")
        print(f"{'='*60}")
        print(f"Train: {train_mask.sum().item():,} samples ({train_fraud} fraud, {train_fraud/train_mask.sum().item()*100:.2f}%)")
        print(f"Val:   {val_mask.sum().item():,} samples ({val_fraud} fraud, {val_fraud/val_mask.sum().item()*100:.2f}%)")
        print(f"Test:  {test_mask.sum().item():,} samples ({test_fraud} fraud, {test_fraud/test_mask.sum().item()*100:.2f}%)")
        print(f"{'='*60}\n")
        
        return train_mask, val_mask, test_mask
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        logits = self.model(
            self.data.x,
            self.data.edge_index,
            self.data.edge_attr
        )
        
        # Get edge weights for regularization
        edge_weights = self.model.get_edge_weights(
            self.data.x,
            self.data.edge_index,
            self.data.edge_attr
        )
        
        # Compute loss only on training nodes
        loss, loss_dict = self.criterion(
            logits[self.data.train_mask],
            self.data.y[self.data.train_mask],
            edge_weights
        )
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        # Calculate training accuracy (use sigmoid for probabilities)
        probs = torch.sigmoid(logits[self.data.train_mask]).squeeze()
        pred = (probs > 0.5).long()
        train_acc = (pred == self.data.y[self.data.train_mask]).float().mean().item()
        
        return loss_dict, train_acc
    
    @torch.no_grad()
    def evaluate(self, mask):
        """
        Evaluate model on given mask
        Args:
            mask: Boolean mask for evaluation
        Returns:
            metrics: Dictionary with evaluation metrics
        """
        self.model.eval()
        
        # Forward pass
        logits = self.model(
            self.data.x,
            self.data.edge_index,
            self.data.edge_attr
        )
        
        # Get edge weights
        edge_weights = self.model.get_edge_weights(
            self.data.x,
            self.data.edge_index,
            self.data.edge_attr
        )
        
        # Compute loss
        loss, loss_dict = self.criterion(
            logits[mask],
            self.data.y[mask],
            edge_weights
        )
        
        # Predictions (use sigmoid for probabilities)
        probs = torch.sigmoid(logits[mask]).squeeze()
        pred = (probs > 0.5).long()
        y_prob = probs.cpu().numpy()
        
        # Ground truth
        y_true = self.data.y[mask].cpu().numpy()
        y_pred = pred.cpu().numpy()
        # y_prob already defined above
        
        # Calculate metrics
        metrics = {
            'loss': loss_dict['total'],
            'accuracy': (pred == self.data.y[mask]).float().mean().item(),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
            'auc_pr': average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
        }
        
        return metrics, y_true, y_pred, y_prob
    
    def train(
        self,
        epochs=200,
        early_stopping_patience=20,
        print_every=10,
        save_best=True
    ):
        """
        Full training loop
        Args:
            epochs: Number of training epochs
            early_stopping_patience: Epochs to wait before early stopping
            print_every: Print metrics every N epochs
            save_best: Save best model based on validation F1
        """
        print(f"\n{'='*60}")
        print("STARTING TRAINING")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Early stopping patience: {early_stopping_patience}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            
            # Train
            loss_dict, train_acc = self.train_epoch()
            
            # Evaluate on validation set
            val_metrics, _, _, _ = self.evaluate(self.data.val_mask)
            
            # Update learning rate
            self.scheduler.step(val_metrics['f1'])
            
            # Store history
            self.history['train_loss'].append(loss_dict['total'])
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc_roc'])
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Check for best model
            if val_metrics['f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.patience_counter = 0
                
                if save_best:
                    self.save_model('best_model.pt')
            else:
                self.patience_counter += 1
            
            # Print progress
            if epoch % print_every == 0 or epoch == 1:
                epoch_time = time.time() - epoch_start
                print(f"Epoch {epoch:3d}/{epochs} ({epoch_time:.2f}s) | "
                      f"Train Loss: {loss_dict['total']:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_metrics['loss']:.4f} | "
                      f"Val F1: {val_metrics['f1']:.4f} | "
                      f"Val AUC: {val_metrics['auc_roc']:.4f}")
            
            # Early stopping
            if self.patience_counter >= early_stopping_patience:
                print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
                print(f"Best validation F1: {self.best_val_f1:.4f} at epoch {self.best_epoch}")
                break
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED")
        print(f"{'='*60}")
        print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} min)")
        print(f"Best epoch: {self.best_epoch}")
        print(f"Best validation F1: {self.best_val_f1:.4f}")
        print(f"{'='*60}\n")
        
        # Load best model
        if save_best:
            self.load_model('best_model.pt')
            print("✓ Loaded best model for final evaluation\n")
    
    def test(self):
        """Evaluate on test set"""
        print(f"\n{'='*60}")
        print("TEST SET EVALUATION")
        print(f"{'='*60}\n")
        
        metrics, y_true, y_pred, y_prob = self.evaluate(self.data.test_mask)
        
        # Print metrics
        print("Performance Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
        print(f"  AUC-PR:    {metrics['auc_pr']:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
        print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
        
        # Classification report
        print(f"\nDetailed Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Legitimate', 'Fraud']))
        
        print(f"{'='*60}\n")
        
        return metrics, y_true, y_pred, y_prob
    
    def save_model(self, filename='model.pt'):
        """Save model checkpoint"""
        save_path = MODELS_DIR / filename
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_val_f1': self.best_val_f1,
            'best_epoch': self.best_epoch,
            'model_config': {
                'num_features': self.model.num_features,
                'hidden_channels': self.model.hidden_channels,
                'num_layers': self.model.num_layers,
                'dropout': self.model.dropout,
                'learn_edge_weights': self.model.learn_edge_weights,
                'num_heads': self.model.num_heads
            }
        }
        
        torch.save(checkpoint, save_path)
        # print(f"✓ Model saved to: {save_path}")
    
    def load_model(self, filename='model.pt'):
        """Load model checkpoint"""
        load_path = MODELS_DIR / filename
        
        checkpoint = torch.load(load_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        self.best_val_f1 = checkpoint['best_val_f1']
        self.best_epoch = checkpoint['best_epoch']
        
        # print(f"✓ Model loaded from: {load_path}")
    
    def save_results(self, test_metrics, filename='training_results.json'):
        """Save training results and test metrics"""
        results_path = MODELS_DIR / filename
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'model_config': {
                'num_features': self.model.num_features,
                'hidden_channels': self.model.hidden_channels,
                'num_layers': self.model.num_layers,
                'dropout': self.model.dropout,
                'learn_edge_weights': self.model.learn_edge_weights,
                'num_heads': self.model.num_heads
            },
            'training': {
                'best_epoch': self.best_epoch,
                'best_val_f1': self.best_val_f1,
                'final_train_loss': self.history['train_loss'][-1],
                'final_train_acc': self.history['train_acc'][-1],
                'final_val_loss': self.history['val_loss'][-1],
                'final_val_acc': self.history['val_acc'][-1],
            },
            'test': test_metrics,
            'history': self.history
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Results saved to: {results_path}")


def main():
    """Main training pipeline"""
    print(f"\n{'='*60}")
    print("FRAUD DETECTION GNN - TRAINING PIPELINE")
    print(f"{'='*60}\n")
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load graph data
    print("\nLoading graph data...")
    data = torch.load(MODELS_DIR / 'graph_data.pt', weights_only=False)
    print(f"✓ Loaded graph with {data.num_nodes:,} nodes and {data.edge_index.shape[1]:,} edges")
    
    # Create model
    print("\nCreating model...")
    model = create_fraud_detection_model(
        num_features=data.x.shape[1],
        hidden_channels=128,
        num_layers=3,
        dropout=0.3,
        learn_edge_weights=True,
        num_heads=4,
        device=device
    )
    
    # Create trainer
    trainer = FraudDetectionTrainer(
        model=model,
        data=data,
        device=device,
        pos_weight=65.0,  # Ratio of negatives to positives (9850/150 ≈ 65 for 1.5% fraud)
        edge_reg_weight=0.01,
        learning_rate=0.001,
        weight_decay=5e-4
    )
    
    # Create train/val/test splits
    train_ratio, val_ratio, _ = TRAIN_VAL_TEST_SPLIT
    trainer.create_splits(train_ratio=train_ratio, val_ratio=val_ratio, seed=42)
    
    # Train model
    trainer.train(
        epochs=200,
        early_stopping_patience=20,
        print_every=10,
        save_best=True
    )
    
    # Evaluate on test set
    test_metrics, y_true, y_pred, y_prob = trainer.test()
    
    # Save final results
    trainer.save_results(test_metrics)
    
    print("\n✓ Training pipeline completed successfully!")
    print(f"✓ Best model saved to: {MODELS_DIR / 'best_model.pt'}")
    print(f"✓ Results saved to: {MODELS_DIR / 'training_results.json'}\n")


if __name__ == "__main__":
    main()
