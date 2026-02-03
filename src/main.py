#!/usr/bin/env python3
"""
Main Execution Script for ST-GAT Intrusion Detection System

Spatio-Temporal Graph Attention Network for Dynamic Intrusion Detection

This script orchestrates the complete pipeline:
1. Data Preprocessing
2. Graph Construction with Time Decay
3. Model Training (Offline)
4. Model Testing (Unseen Data)
5. Results Visualization

Author: AI Model Project
Date: January 2026
"""

import os
import sys
import time
import warnings
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    TRAIN_DATASETS, TEST_DATASET, MODEL_DIR, MODEL_PATH, RESULTS_DIR,
    DEVICE, RANDOM_SEED, EPOCHS, BATCH_SIZE, TRAIN_VAL_SPLIT
)
from preprocessing import DataPreprocessor
from graph_construction import FlowBasedGraphBuilder, DynamicGraphBuilder
from model import STGATClassifier, create_model
from training import Trainer, prepare_data_loaders, get_label_distribution
from testing import Tester, prepare_test_loader


def set_seed(seed=RANDOM_SEED):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_banner():
    """Print project banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║     🔐 SPATIO-TEMPORAL GRAPH ATTENTION NETWORK               ║
    ║        FOR DYNAMIC INTRUSION DETECTION                       ║
    ║                                                              ║
    ║     ST-GAT IDS - Training & Testing Pipeline                 ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_config():
    """Print configuration summary"""
    print("\n" + "=" * 60)
    print("CONFIGURATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Random Seed: {RANDOM_SEED}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Train/Val Split: {TRAIN_VAL_SPLIT}")
    print(f"\nTraining Datasets:")
    for name, path in TRAIN_DATASETS.items():
        print(f"  - {name}: {path}")
    print(f"\nTest Dataset (Unseen):")
    print(f"  - {TEST_DATASET}")
    print("=" * 60)


def phase_1_preprocessing():
    """
    Phase 1: Data Preprocessing
    - Load CSV files
    - Clean and normalize features
    - Encode labels
    """
    print("\n" + "▓" * 60)
    print("PHASE 1: DATA PREPROCESSING")
    print("▓" * 60)
    
    preprocessor = DataPreprocessor()
    
    # Load training data
    train_df, feature_cols = preprocessor.load_training_data()
    
    # Save scaler for later use
    scaler_path = os.path.join(MODEL_DIR, 'scaler.joblib')
    os.makedirs(MODEL_DIR, exist_ok=True)
    preprocessor.save_scaler(scaler_path)
    
    return preprocessor, train_df, feature_cols


def phase_2_graph_construction(df, feature_cols):
    """
    Phase 2: Dynamic Graph Construction
    - Create temporal windows
    - Build graph snapshots
    - Apply time decay mechanism
    """
    print("\n" + "▓" * 60)
    print("PHASE 2: DYNAMIC GRAPH CONSTRUCTION")
    print("▓" * 60)
    
    # Use flow-based graph builder (more robust for large datasets)
    builder = FlowBasedGraphBuilder(
        nodes_per_graph=500,  # Flows per graph
        overlap=100           # Overlap for temporal continuity
    )
    
    graphs = builder.build_graph_sequence(df, feature_cols)
    
    # Validate graphs
    valid_graphs = []
    for g in graphs:
        if g.x.shape[0] > 0 and g.edge_index.shape[1] > 0:
            valid_graphs.append(g)
    
    print(f"Valid graphs: {len(valid_graphs)} / {len(graphs)}")
    
    return valid_graphs


def phase_3_training(graphs, input_dim):
    """
    Phase 3: Model Training (Offline)
    - Initialize model
    - Train with class balancing
    - Early stopping
    - Save best model
    """
    print("\n" + "▓" * 60)
    print("PHASE 3: MODEL TRAINING (OFFLINE)")
    print("▓" * 60)
    
    # Get label distribution
    all_labels = get_label_distribution(graphs)
    
    # Compute class weights for imbalanced data
    unique, counts = np.unique(all_labels, return_counts=True)
    total = len(all_labels)
    
    # Inverse frequency weighting
    if len(unique) == 2:
        weight_benign = total / (2 * counts[0]) if counts[0] > 0 else 1.0
        weight_attack = total / (2 * counts[1]) if counts[1] > 0 else 1.0
        # Cap the maximum weight ratio
        max_ratio = 5.0
        if weight_attack / weight_benign > max_ratio:
            weight_attack = weight_benign * max_ratio
        class_weights = [weight_benign, weight_attack]
    else:
        class_weights = [1.0, 1.0]
    
    print(f"\nComputed class weights: {class_weights}")
    
    # Prepare data loaders
    train_loader, val_loader = prepare_data_loaders(
        graphs, 
        train_ratio=TRAIN_VAL_SPLIT,
        batch_size=BATCH_SIZE
    )
    
    # Create model
    print(f"\nCreating ST-GAT model with input dimension: {input_dim}")
    model = STGATClassifier(
        input_dim=input_dim,
        num_classes=2,
        hidden_dim=128,
        heads=8,
        dropout=0.3
    )
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(model, device=DEVICE, class_weights=class_weights)
    
    # Train model
    history = trainer.train(train_loader, val_loader, epochs=EPOCHS)
    
    return model, trainer, history


def phase_4_testing(preprocessor, model):
    """
    Phase 4: Model Testing (Unseen Data)
    - Load test data
    - Build graphs using same pipeline
    - Perform inference only
    - Compute all metrics
    """
    print("\n" + "▓" * 60)
    print("PHASE 4: MODEL TESTING (UNSEEN DATA)")
    print("▓" * 60)
    
    print("\n⚠️  Testing on COMPLETELY UNSEEN dataset: Edge-IIoTSet-2022")
    print("❌ NO retraining")
    print("❌ NO parameter updates")
    print("✓  Inference only")
    
    # Load test data
    test_df, feature_cols = preprocessor.load_test_data()
    
    # Sample test data if too large (memory management)
    max_test_samples = 500000
    if len(test_df) > max_test_samples:
        print(f"\n⚠️ Sampling {max_test_samples} from {len(test_df)} test samples (memory management)")
        # Stratified sampling to maintain class distribution
        from sklearn.model_selection import train_test_split
        _, test_df = train_test_split(
            test_df, test_size=max_test_samples/len(test_df), 
            stratify=test_df['Label'], random_state=RANDOM_SEED
        )
        print(f"Sampled test data: {len(test_df)} samples")
    
    # Build graphs for test data
    builder = FlowBasedGraphBuilder(nodes_per_graph=500, overlap=100)
    test_graphs = builder.build_graph_sequence(test_df, feature_cols)
    
    # Filter valid graphs
    valid_test_graphs = [g for g in test_graphs if g.x.shape[0] > 0 and g.edge_index.shape[1] > 0]
    print(f"Valid test graphs: {len(valid_test_graphs)}")
    
    # Prepare test loader
    test_loader = prepare_test_loader(valid_test_graphs, batch_size=BATCH_SIZE)
    
    # Create tester
    tester = Tester(model, device=DEVICE)
    
    # Load best model
    tester.load_model(MODEL_PATH)
    
    # Run testing
    results = tester.test(test_loader)
    
    # Generate report
    tester.generate_report(results)
    
    return results


def print_final_results(results):
    """Print final results summary"""
    print("\n" + "═" * 60)
    print("FINAL RESULTS SUMMARY")
    print("═" * 60)
    
    print(f"""
    ┌────────────────────────────────────────────────────────┐
    │                  PERFORMANCE METRICS                   │
    ├────────────────────────────────────────────────────────┤
    │  Accuracy:     {results['accuracy']:.4f}  │  Precision:   {results['precision']:.4f}  │
    │  Recall:       {results['recall']:.4f}  │  F1-Score:    {results['f1_score']:.4f}  │
    │  ROC-AUC:      {results['roc_auc']:.4f}  │  MCC:         {results['mcc']:.4f}  │
    └────────────────────────────────────────────────────────┘
    """)
    
    # Check if industrial standards are met
    standards_met = (
        results['accuracy'] >= 0.90 and
        results['precision'] >= 0.85 and
        results['recall'] >= 0.85 and
        results['f1_score'] >= 0.88
    )
    
    if standards_met:
        print("    ✅ ALL INDUSTRIAL STANDARDS MET!")
    else:
        print("    ⚠️  Some metrics below industrial standards")
        print("    Consider: More training data, hyperparameter tuning, or feature engineering")


def main():
    """Main execution function"""
    start_time = time.time()
    
    # Print banner and config
    print_banner()
    print_config()
    
    # Set random seeds
    set_seed(RANDOM_SEED)
    
    # Phase 1: Preprocessing
    preprocessor, train_df, feature_cols = phase_1_preprocessing()
    
    # Phase 2: Graph Construction
    graphs = phase_2_graph_construction(train_df, feature_cols)
    
    # Get input dimension (features + degree)
    input_dim = graphs[0].x.shape[1]
    print(f"\nInput dimension: {input_dim}")
    
    # Phase 3: Training
    model, trainer, history = phase_3_training(graphs, input_dim)
    
    # Phase 4: Testing
    results = phase_4_testing(preprocessor, model)
    
    # Print final results
    print_final_results(results)
    
    # Total time
    total_time = time.time() - start_time
    print(f"\n⏱️  Total execution time: {total_time/60:.2f} minutes")
    print(f"📁 Results saved to: {RESULTS_DIR}")
    print(f"🔧 Model saved to: {MODEL_PATH}")
    
    print("\n" + "═" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("═" * 60)


if __name__ == "__main__":
    main()
