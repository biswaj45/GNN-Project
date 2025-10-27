"""Display training results summary"""
import json

with open('models/training_results.json', 'r') as f:
    r = json.load(f)

print('\n' + '='*60)
print('TRAINING RESULTS SUMMARY')
print('='*60)
print(f'\nTraining completed at: {r["timestamp"]}')
print(f'\n Best Epoch: {r["training"]["best_epoch"]}')
print(f'Best Val F1: {r["training"]["best_val_f1"]:.4f}')
print(f'\nFinal Training:')
print(f'  Loss: {r["training"]["final_train_loss"]:.4f}')
print(f'  Accuracy: {r["training"]["final_train_acc"]:.4f}')
print(f'\nTest Set Performance:')
print(f'  Accuracy:  {r["test"]["accuracy"]:.4f}')
print(f'  Precision: {r["test"]["precision"]:.4f}')
print(f'  Recall:    {r["test"]["recall"]:.4f}')
print(f'  F1 Score:  {r["test"]["f1"]:.4f}')
print(f'  AUC-ROC:   {r["test"]["auc_roc"]:.4f}')
print(f'  AUC-PR:    {r["test"]["auc_pr"]:.4f}')
print('='*60 + '\n')
