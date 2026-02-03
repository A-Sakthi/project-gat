"""
Testing Module for ST-GAT Intrusion Detection System

This module handles:
1. Loading trained model
2. Testing on unseen data (Edge-IIoTSet-2022)
3. Computing all evaluation metrics
4. Generating classification reports
5. Visualizing results
"""

import os
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import json
from tqdm import tqdm

from config import MODEL_PATH, RESULTS_DIR, DEVICE, BATCH_SIZE
from model import STGATClassifier


class Tester:
    """Handles complete testing pipeline"""
    
    def __init__(self, model, device=DEVICE):
        self.model = model.to(device)
        self.device = device
        
        # Ensure results directory exists
        os.makedirs(RESULTS_DIR, exist_ok=True)
    
    def load_model(self, path=MODEL_PATH):
        """Load trained model - FREEZE all parameters"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # ❌ NO RETRAINING - Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.model.eval()
        print(f"✓ Model loaded from {path}")
        print("✓ All parameters frozen (inference mode)")
    
    def test(self, test_loader):
        """
        Test the model on unseen data
        
        ❌ No retraining
        ❌ No parameter updates
        """
        print("\n" + "=" * 60)
        print("TESTING PHASE (INFERENCE ONLY)")
        print("=" * 60)
        
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():  # No gradients computed
            for batch in tqdm(test_loader, desc="Testing"):
                batch = batch.to(self.device)
                
                # Forward pass only
                logits = self.model(batch.x, batch.edge_index, batch.batch)
                
                # Get predictions
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                labels = batch.y.cpu().numpy()
                
                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(labels)
        
        # Compute all metrics
        results = self.compute_all_metrics(all_labels, all_preds, all_probs)
        
        # Save results
        self.save_results(results)
        
        # Generate visualizations
        self.plot_confusion_matrix(all_labels, all_preds)
        self.plot_roc_curve(all_labels, all_probs)
        self.plot_precision_recall_curve(all_labels, all_probs)
        
        return results
    
    def compute_all_metrics(self, labels, predictions, probabilities):
        """Compute comprehensive evaluation metrics"""
        print("\n" + "-" * 40)
        print("EVALUATION METRICS")
        print("-" * 40)
        
        # Basic metrics
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, average='binary', zero_division=0)
        recall = recall_score(labels, predictions, average='binary', zero_division=0)
        f1 = f1_score(labels, predictions, average='binary', zero_division=0)
        
        # ROC-AUC
        try:
            roc_auc = roc_auc_score(labels, probabilities)
        except:
            roc_auc = 0.0
        
        # Average Precision
        try:
            avg_precision = average_precision_score(labels, probabilities)
        except:
            avg_precision = 0.0
        
        # Confusion Matrix
        cm = confusion_matrix(labels, predictions)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        
        # Additional metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
        
        # Detection Rate (same as Recall)
        detection_rate = recall
        
        # Matthews Correlation Coefficient
        from sklearn.metrics import matthews_corrcoef
        mcc = matthews_corrcoef(labels, predictions)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'average_precision': avg_precision,
            'specificity': specificity,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'detection_rate': detection_rate,
            'mcc': mcc,
            'confusion_matrix': {
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn),
                'true_positive': int(tp)
            },
            'total_samples': len(labels),
            'benign_samples': int((np.array(labels) == 0).sum()),
            'attack_samples': int((np.array(labels) == 1).sum())
        }
        
        # Print results
        print(f"\n{'Metric':<25} {'Value':>10}")
        print("=" * 40)
        print(f"{'Accuracy':<25} {accuracy:>10.4f}")
        print(f"{'Precision':<25} {precision:>10.4f}")
        print(f"{'Recall (Detection Rate)':<25} {recall:>10.4f}")
        print(f"{'F1-Score':<25} {f1:>10.4f}")
        print(f"{'ROC-AUC':<25} {roc_auc:>10.4f}")
        print(f"{'Specificity':<25} {specificity:>10.4f}")
        print(f"{'False Positive Rate':<25} {fpr:>10.4f}")
        print(f"{'MCC':<25} {mcc:>10.4f}")
        print("=" * 40)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(labels, predictions, 
                                    target_names=['Benign', 'Attack'],
                                    zero_division=0))
        
        # Check if metrics meet industrial standards
        self.check_industrial_standards(results)
        
        return results
    
    def check_industrial_standards(self, results):
        """Check if metrics meet industrial standards"""
        print("\n" + "-" * 40)
        print("INDUSTRIAL STANDARDS CHECK")
        print("-" * 40)
        
        standards = {
            'accuracy': 0.90,
            'precision': 0.85,
            'recall': 0.90,
            'f1_score': 0.88,
            'roc_auc': 0.90
        }
        
        for metric, threshold in standards.items():
            value = results.get(metric, 0)
            status = "✓ PASS" if value >= threshold else "✗ FAIL"
            print(f"{metric:<15}: {value:.4f} (threshold: {threshold:.2f}) {status}")
    
    def save_results(self, results):
        """Save results to JSON file"""
        results_path = os.path.join(RESULTS_DIR, 'test_results.json')
        
        # Convert numpy types to Python types for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.floating):
                serializable_results[key] = float(value)
            elif isinstance(value, np.integer):
                serializable_results[key] = int(value)
            else:
                serializable_results[key] = value
        
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=4)
        
        print(f"\n✓ Results saved to {results_path}")
    
    def plot_confusion_matrix(self, labels, predictions):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Benign', 'Attack'],
                    yticklabels=['Benign', 'Attack'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix - Test Dataset')
        
        # Add percentages
        total = np.sum(cm)
        for i in range(2):
            for j in range(2):
                plt.text(j + 0.5, i + 0.7, f'({100*cm[i,j]/total:.1f}%)',
                        ha='center', va='center', fontsize=10, color='gray')
        
        plt.tight_layout()
        cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=150)
        plt.close()
        print(f"✓ Confusion matrix saved to {cm_path}")
    
    def plot_roc_curve(self, labels, probabilities):
        """Plot and save ROC curve"""
        fpr, tpr, thresholds = roc_curve(labels, probabilities)
        roc_auc = roc_auc_score(labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        roc_path = os.path.join(RESULTS_DIR, 'roc_curve.png')
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f"✓ ROC curve saved to {roc_path}")
    
    def plot_precision_recall_curve(self, labels, probabilities):
        """Plot and save Precision-Recall curve"""
        precision, recall, thresholds = precision_recall_curve(labels, probabilities)
        avg_precision = average_precision_score(labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {avg_precision:.4f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        
        plt.tight_layout()
        pr_path = os.path.join(RESULTS_DIR, 'precision_recall_curve.png')
        plt.savefig(pr_path, dpi=150)
        plt.close()
        print(f"✓ Precision-Recall curve saved to {pr_path}")
    
    def generate_report(self, results):
        """Generate a comprehensive test report"""
        report_path = os.path.join(RESULTS_DIR, 'test_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("ST-GAT INTRUSION DETECTION SYSTEM - TEST REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("TEST DATASET: CIC-BCCC-NRC-Edge-IIoTSet-2022 (Unseen)\n\n")
            
            f.write("-" * 40 + "\n")
            f.write("DATASET STATISTICS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Total Samples: {results['total_samples']}\n")
            f.write(f"Benign Samples: {results['benign_samples']}\n")
            f.write(f"Attack Samples: {results['attack_samples']}\n\n")
            
            f.write("-" * 40 + "\n")
            f.write("PERFORMANCE METRICS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"Precision: {results['precision']:.4f}\n")
            f.write(f"Recall: {results['recall']:.4f}\n")
            f.write(f"F1-Score: {results['f1_score']:.4f}\n")
            f.write(f"ROC-AUC: {results['roc_auc']:.4f}\n")
            f.write(f"Specificity: {results['specificity']:.4f}\n")
            f.write(f"Detection Rate: {results['detection_rate']:.4f}\n")
            f.write(f"MCC: {results['mcc']:.4f}\n\n")
            
            f.write("-" * 40 + "\n")
            f.write("CONFUSION MATRIX\n")
            f.write("-" * 40 + "\n")
            cm = results['confusion_matrix']
            f.write(f"True Negatives: {cm['true_negative']}\n")
            f.write(f"False Positives: {cm['false_positive']}\n")
            f.write(f"False Negatives: {cm['false_negative']}\n")
            f.write(f"True Positives: {cm['true_positive']}\n")
        
        print(f"✓ Test report saved to {report_path}")


def prepare_test_loader(graphs, batch_size=BATCH_SIZE):
    """Prepare test data loader"""
    test_loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    print(f"Test loader created with {len(graphs)} graphs")
    return test_loader


if __name__ == "__main__":
    # This module is typically called from main.py
    print("Testing module loaded. Use main.py to run full pipeline.")
