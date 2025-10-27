"""
Module 16: Model Evaluation and Analysis
Comprehensive evaluation including fraud ring detection analysis, threshold optimization, and error analysis
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
import json
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve, roc_curve, auc,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import MODELS_DIR, DATA_DIR
from gnn.model import create_fraud_detection_model


class ModelEvaluator:
    """Comprehensive model evaluation and analysis"""
    
    def __init__(self, model, data, device='cpu'):
        """
        Initialize evaluator
        Args:
            model: Trained GNN model
            data: PyG Data object with graph
            device: 'cpu' or 'cuda'
        """
        self.model = model.to(device)
        self.data = data.to(device)
        self.device = device
        
        # Create splits if not present
        if not hasattr(self.data, 'test_mask'):
            self._create_splits()
        
        # Get predictions
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                self.data.x,
                self.data.edge_index,
                self.data.edge_attr
            )
            self.probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            self.labels = self.data.y.cpu().numpy()
    
    def _create_splits(self, train_ratio=0.70, val_ratio=0.15, seed=42):
        """Create train/val/test splits using same logic as training"""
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
        
        self.data.train_mask = train_mask.to(self.device)
        self.data.val_mask = val_mask.to(self.device)
        self.data.test_mask = test_mask.to(self.device)
    
    def threshold_analysis(self, mask_name='test'):
        """
        Analyze performance across different classification thresholds
        Args:
            mask_name: Which mask to use ('train', 'val', 'test')
        Returns:
            DataFrame with metrics at different thresholds
        """
        mask = getattr(self.data, f'{mask_name}_mask').cpu().numpy()
        y_true = self.labels[mask]
        y_prob = self.probs[mask]
        
        thresholds = np.linspace(0.0, 1.0, 101)
        results = []
        
        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + tn + fp + fn)
            
            results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'accuracy': accuracy,
                'tp': tp,
                'fp': fp,
                'tn': tn,
                'fn': fn
            })
        
        df = pd.DataFrame(results)
        
        # Find optimal thresholds
        best_f1_idx = df['f1'].idxmax()
        best_f1_threshold = df.loc[best_f1_idx, 'threshold']
        
        print(f"\n{'='*70}")
        print(f"THRESHOLD ANALYSIS ({mask_name.upper()} SET)")
        print(f"{'='*70}")
        print(f"\nOptimal Threshold (max F1): {best_f1_threshold:.3f}")
        print(f"  Precision: {df.loc[best_f1_idx, 'precision']:.4f}")
        print(f"  Recall:    {df.loc[best_f1_idx, 'recall']:.4f}")
        print(f"  F1 Score:  {df.loc[best_f1_idx, 'f1']:.4f}")
        print(f"  TP: {df.loc[best_f1_idx, 'tp']:.0f}, FP: {df.loc[best_f1_idx, 'fp']:.0f}, "
              f"FN: {df.loc[best_f1_idx, 'fn']:.0f}, TN: {df.loc[best_f1_idx, 'tn']:.0f}")
        
        # Find threshold for high recall (e.g., 80%)
        high_recall_rows = df[df['recall'] >= 0.8]
        if len(high_recall_rows) > 0:
            high_recall_idx = high_recall_rows['precision'].idxmax()
            print(f"\nHigh Recall Threshold (recall ≥ 80%):")
            print(f"  Threshold: {df.loc[high_recall_idx, 'threshold']:.3f}")
            print(f"  Precision: {df.loc[high_recall_idx, 'precision']:.4f}")
            print(f"  Recall:    {df.loc[high_recall_idx, 'recall']:.4f}")
            print(f"  F1 Score:  {df.loc[high_recall_idx, 'f1']:.4f}")
            print(f"  TP: {df.loc[high_recall_idx, 'tp']:.0f}, FP: {df.loc[high_recall_idx, 'fp']:.0f}")
        
        print(f"{'='*70}\n")
        
        return df
    
    def fraud_ring_analysis(self):
        """
        Analyze model performance on fraud rings vs isolated fraudsters
        """
        print(f"\n{'='*70}")
        print("FRAUD RING DETECTION ANALYSIS")
        print(f"{'='*70}\n")
        
        # Get edge connectivity
        edge_index = self.data.edge_index.cpu().numpy()
        
        # Find nodes with fraud ring connections (degree > 0)
        node_degrees = np.zeros(self.data.num_nodes, dtype=int)
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[:, i]
            node_degrees[src] += 1
            node_degrees[dst] += 1
        
        # Identify fraud cases in/out of rings
        fraud_mask = self.labels == 1
        in_ring_mask = (node_degrees > 0) & fraud_mask
        isolated_mask = (node_degrees == 0) & fraud_mask
        
        num_frauds_in_rings = in_ring_mask.sum()
        num_isolated_frauds = isolated_mask.sum()
        
        print(f"Total fraud cases: {fraud_mask.sum()}")
        print(f"  In fraud rings (degree > 0): {num_frauds_in_rings} ({num_frauds_in_rings/fraud_mask.sum()*100:.1f}%)")
        print(f"  Isolated (degree = 0): {num_isolated_frauds} ({num_isolated_frauds/fraud_mask.sum()*100:.1f}%)")
        
        # Test set performance breakdown
        test_mask = self.data.test_mask.cpu().numpy()
        test_frauds_in_rings = in_ring_mask & test_mask
        test_frauds_isolated = isolated_mask & test_mask
        
        if test_frauds_in_rings.sum() > 0:
            ring_probs = self.probs[test_frauds_in_rings]
            ring_preds = (ring_probs >= 0.5).astype(int)
            ring_recall = ring_preds.sum() / len(ring_preds)
            
            print(f"\nTest Set - Fraud Ring Detection:")
            print(f"  Frauds in rings: {test_frauds_in_rings.sum()}")
            print(f"  Detected: {ring_preds.sum()}")
            print(f"  Recall: {ring_recall:.2%}")
            print(f"  Avg probability: {ring_probs.mean():.4f}")
        
        if test_frauds_isolated.sum() > 0:
            isolated_probs = self.probs[test_frauds_isolated]
            isolated_preds = (isolated_probs >= 0.5).astype(int)
            isolated_recall = isolated_preds.sum() / len(isolated_preds)
            
            print(f"\nTest Set - Isolated Fraud Detection:")
            print(f"  Isolated frauds: {test_frauds_isolated.sum()}")
            print(f"  Detected: {isolated_preds.sum()}")
            print(f"  Recall: {isolated_recall:.2%}")
            print(f"  Avg probability: {isolated_probs.mean():.4f}")
        
        print(f"\n{'='*70}\n")
        
        return {
            'total_frauds': fraud_mask.sum(),
            'frauds_in_rings': num_frauds_in_rings,
            'isolated_frauds': num_isolated_frauds,
            'test_ring_recall': ring_recall if test_frauds_in_rings.sum() > 0 else 0,
            'test_isolated_recall': isolated_recall if test_frauds_isolated.sum() > 0 else 0
        }
    
    def error_analysis(self, mask_name='test', top_k=10):
        """
        Analyze false positives and false negatives
        Args:
            mask_name: Which mask to use
            top_k: Number of top errors to show
        """
        mask = getattr(self.data, f'{mask_name}_mask').cpu().numpy()
        y_true = self.labels[mask]
        y_prob = self.probs[mask]
        y_pred = (y_prob >= 0.5).astype(int)
        
        # Get indices in original data
        indices = np.where(mask)[0]
        
        # False Positives (predicted fraud, actually legitimate)
        fp_mask = (y_pred == 1) & (y_true == 0)
        fp_indices = indices[fp_mask]
        fp_probs = y_prob[fp_mask]
        
        # False Negatives (predicted legitimate, actually fraud)
        fn_mask = (y_pred == 0) & (y_true == 1)
        fn_indices = indices[fn_mask]
        fn_probs = y_prob[fn_mask]
        
        print(f"\n{'='*70}")
        print(f"ERROR ANALYSIS ({mask_name.upper()} SET)")
        print(f"{'='*70}\n")
        
        print(f"False Positives: {len(fp_indices)} (predicted fraud, actually legit)")
        if len(fp_indices) > 0:
            top_fp_idx = np.argsort(fp_probs)[-top_k:][::-1]
            print(f"\nTop {min(top_k, len(fp_indices))} highest confidence FPs:")
            for i, idx in enumerate(top_fp_idx[:top_k]):
                node_idx = fp_indices[idx]
                prob = fp_probs[idx]
                print(f"  {i+1}. Node {node_idx}: probability = {prob:.4f}")
        
        print(f"\nFalse Negatives: {len(fn_indices)} (predicted legit, actually fraud)")
        if len(fn_indices) > 0:
            top_fn_idx = np.argsort(fn_probs)[:top_k]
            print(f"\nTop {min(top_k, len(fn_indices))} lowest confidence FNs (missed frauds):")
            for i, idx in enumerate(top_fn_idx[:top_k]):
                node_idx = fn_indices[idx]
                prob = fn_probs[idx]
                print(f"  {i+1}. Node {node_idx}: probability = {prob:.4f}")
        
        print(f"\n{'='*70}\n")
        
        return {
            'fp_indices': fp_indices.tolist(),
            'fn_indices': fn_indices.tolist(),
            'fp_probs': fp_probs.tolist(),
            'fn_probs': fn_probs.tolist()
        }
    
    def probability_distribution_analysis(self):
        """Analyze probability distributions for fraud vs legitimate cases"""
        test_mask = self.data.test_mask.cpu().numpy()
        test_labels = self.labels[test_mask]
        test_probs = self.probs[test_mask]
        
        fraud_probs = test_probs[test_labels == 1]
        legit_probs = test_probs[test_labels == 0]
        
        print(f"\n{'='*70}")
        print("PROBABILITY DISTRIBUTION ANALYSIS")
        print(f"{'='*70}\n")
        
        print("Fraud cases:")
        print(f"  Count: {len(fraud_probs)}")
        print(f"  Mean: {fraud_probs.mean():.4f}")
        print(f"  Median: {np.median(fraud_probs):.4f}")
        print(f"  Std: {fraud_probs.std():.4f}")
        print(f"  Min: {fraud_probs.min():.4f}")
        print(f"  Max: {fraud_probs.max():.4f}")
        
        print("\nLegitimate cases:")
        print(f"  Count: {len(legit_probs)}")
        print(f"  Mean: {legit_probs.mean():.4f}")
        print(f"  Median: {np.median(legit_probs):.4f}")
        print(f"  Std: {legit_probs.std():.4f}")
        print(f"  Min: {legit_probs.min():.4f}")
        print(f"  Max: {legit_probs.max():.4f}")
        
        print(f"\n{'='*70}\n")
        
        return {
            'fraud': {
                'mean': float(fraud_probs.mean()),
                'median': float(np.median(fraud_probs)),
                'std': float(fraud_probs.std())
            },
            'legitimate': {
                'mean': float(legit_probs.mean()),
                'median': float(np.median(legit_probs)),
                'std': float(legit_probs.std())
            }
        }
    
    def generate_plots(self, output_dir=None):
        """Generate evaluation plots"""
        if output_dir is None:
            output_dir = MODELS_DIR / 'evaluation_plots'
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        test_mask = self.data.test_mask.cpu().numpy()
        y_true = self.labels[test_mask]
        y_prob = self.probs[test_mask]
        
        # 1. ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(output_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.savefig(output_dir / 'precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Probability Distribution
        fraud_probs = y_prob[y_true == 1]
        legit_probs = y_prob[y_true == 0]
        
        plt.figure(figsize=(10, 6))
        plt.hist(legit_probs, bins=50, alpha=0.6, label='Legitimate', color='green', density=True)
        plt.hist(fraud_probs, bins=50, alpha=0.6, label='Fraud', color='red', density=True)
        plt.axvline(x=0.5, color='black', linestyle='--', label='Threshold = 0.5')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Density')
        plt.title('Probability Distribution: Fraud vs Legitimate')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(output_dir / 'probability_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Plots saved to: {output_dir}")
        
        return str(output_dir)
    
    def save_evaluation_results(self, results, filename='evaluation_results.json'):
        """Save all evaluation results to JSON"""
        output_path = MODELS_DIR / filename
        
        # Convert numpy types to Python native types
        def convert_to_native(obj):
            if isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        results = convert_to_native(results)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Evaluation results saved to: {output_path}")


def main():
    """Main evaluation pipeline"""
    print(f"\n{'='*70}")
    print("FRAUD DETECTION GNN - COMPREHENSIVE EVALUATION")
    print(f"{'='*70}\n")
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load graph data
    print("\nLoading graph data...")
    data = torch.load(MODELS_DIR / 'graph_data.pt', weights_only=False)
    print(f"✓ Loaded graph with {data.num_nodes:,} nodes")
    
    # Load trained model
    print("\nLoading trained model...")
    checkpoint = torch.load(MODELS_DIR / 'best_model.pt', map_location=device, weights_only=False)
    
    model_config = checkpoint['model_config']
    model = create_fraud_detection_model(
        num_features=model_config['num_features'],
        hidden_channels=model_config['hidden_channels'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout'],
        learn_edge_weights=model_config['learn_edge_weights'],
        num_heads=model_config['num_heads'],
        device=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded model from epoch {checkpoint['best_epoch']}")
    
    # Create evaluator
    evaluator = ModelEvaluator(model, data, device)
    
    # Run evaluations
    print("\n" + "="*70)
    print("RUNNING COMPREHENSIVE EVALUATION")
    print("="*70)
    
    # 1. Threshold analysis
    threshold_df = evaluator.threshold_analysis('test')
    
    # 2. Fraud ring analysis
    ring_results = evaluator.fraud_ring_analysis()
    
    # 3. Error analysis
    error_results = evaluator.error_analysis('test', top_k=10)
    
    # 4. Probability distribution
    prob_dist = evaluator.probability_distribution_analysis()
    
    # 5. Generate plots
    print("Generating evaluation plots...")
    plot_dir = evaluator.generate_plots()
    
    # Compile all results
    results = {
        'threshold_analysis': threshold_df.to_dict('records'),
        'fraud_ring_analysis': ring_results,
        'error_analysis': error_results,
        'probability_distribution': prob_dist,
        'plot_directory': plot_dir
    }
    
    # Save results
    evaluator.save_evaluation_results(results)
    
    print(f"\n{'='*70}")
    print("EVALUATION COMPLETED")
    print(f"{'='*70}\n")
    print("✓ All evaluations completed successfully!")
    print(f"✓ Results saved to: {MODELS_DIR / 'evaluation_results.json'}")
    print(f"✓ Plots saved to: {plot_dir}\n")


if __name__ == "__main__":
    main()
