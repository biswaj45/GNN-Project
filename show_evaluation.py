"""
Quick script to display evaluation summary
"""
import json
from pathlib import Path

results_path = Path('models/evaluation_results.json')

with open(results_path) as f:
    results = json.load(f)

print("\n" + "="*80)
print("FRAUD DETECTION GNN - EVALUATION SUMMARY")
print("="*80)

print("\n📊 KEY FINDINGS:")
print("-" * 80)

# Fraud Ring Analysis
ring_analysis = results['fraud_ring_analysis']
print(f"\n1. FRAUD RING DETECTION:")
print(f"   • Total frauds: {ring_analysis['total_frauds']}")
print(f"   • In fraud rings: {ring_analysis['frauds_in_rings']} ({ring_analysis['frauds_in_rings']/ring_analysis['total_frauds']*100:.1f}%)")
print(f"   • Isolated frauds: {ring_analysis['isolated_frauds']} ({ring_analysis['isolated_frauds']/ring_analysis['total_frauds']*100:.1f}%)")
print(f"\n   Test Set Performance:")
print(f"   • Fraud ring recall: {ring_analysis['test_ring_recall']:.2%}")
print(f"   • Isolated fraud recall: {ring_analysis['test_isolated_recall']:.2%}")
print(f"\n   ⚠️  Observation: Model better at detecting ISOLATED frauds than fraud rings!")
print(f"      This is unexpected - GNN should excel at fraud rings due to graph structure.")

# Probability Distribution
prob_dist = results['probability_distribution']
print(f"\n2. PROBABILITY DISTRIBUTION:")
print(f"   Fraud cases:")
print(f"   • Mean: {prob_dist['fraud']['mean']:.4f}")
print(f"   • Std:  {prob_dist['fraud']['std']:.4f}")
print(f"\n   Legitimate cases:")
print(f"   • Mean: {prob_dist['legitimate']['mean']:.4f}")
print(f"   • Std:  {prob_dist['legitimate']['std']:.4f}")
print(f"\n   Separation: {prob_dist['fraud']['mean'] - prob_dist['legitimate']['mean']:.4f}")
print(f"   ⚠️  Very small separation - probabilities heavily overlap around 0.5")

# Threshold Analysis
thresholds = results['threshold_analysis']
best_f1 = max(thresholds, key=lambda x: x['f1'])
high_recall = [t for t in thresholds if t['recall'] >= 0.8]

print(f"\n3. THRESHOLD OPTIMIZATION:")
print(f"   Current (threshold = 0.5):")
print(f"   • Precision: {best_f1['precision']:.2%}")
print(f"   • Recall: {best_f1['recall']:.2%}")
print(f"   • F1: {best_f1['f1']:.4f}")
print(f"   • TP={best_f1['tp']:.0f}, FP={best_f1['fp']:.0f}, FN={best_f1['fn']:.0f}, TN={best_f1['tn']:.0f}")

if high_recall:
    hr = high_recall[0]
    print(f"\n   High Recall Option (threshold = {hr['threshold']:.3f}):")
    print(f"   • Precision: {hr['precision']:.2%}")
    print(f"   • Recall: {hr['recall']:.2%}")
    print(f"   • F1: {hr['f1']:.4f}")
    print(f"   • TP={hr['tp']:.0f}, FP={hr['fp']:.0f}, FN={hr['fn']:.0f}, TN={hr['tn']:.0f}")
    print(f"   💡 Catches {hr['tp']:.0f}/22 frauds but with {hr['fp']:.0f} false alarms")

# Error Analysis
errors = results['error_analysis']
print(f"\n4. ERROR ANALYSIS:")
print(f"   • False Positives: {len(errors['fp_indices'])}")
print(f"     Highest FP confidence: {max(errors['fp_probs']):.4f}")
print(f"   • False Negatives: {len(errors['fn_indices'])}")
print(f"     Lowest FN confidence: {min(errors['fn_probs']):.4f}")
print(f"\n   ⚠️  All predictions cluster tightly around 0.5 (0.48-0.52 range)")

print("\n" + "="*80)
print("💡 RECOMMENDATIONS:")
print("="*80)
print("\n1. Model is under-confident: All probabilities cluster near 0.5")
print("   → Consider: More training epochs, higher learning rate, different loss function")
print("\n2. Fraud ring detection is WORSE than isolated detection (22% vs 54%)")
print("   → GNN should leverage graph structure better")
print("   → Check: Are fraud ring edges being utilized? Edge weight learning effective?")
print("\n3. For production use:")
print("   → Lower threshold to 0.49 for ~95% recall (catches 21/22 frauds)")
print("   → Accept ~300 false positives for manual review")
print("   → Or keep threshold at 0.5 for balanced approach (9/22 caught, 28 FPs)")
print("\n4. Next steps:")
print("   → Analyze feature importance to understand what drives predictions")
print("   → Visualize fraud rings to see if graph structure is being used")
print("   → Consider focal loss or other techniques to improve model confidence")

print("\n" + "="*80 + "\n")
