"""
Data Preprocessing Module for ST-GAT Intrusion Detection System

This module handles:
1. Loading and cleaning CSV files
2. Feature normalization
3. Handling missing/infinite values
4. Label encoding (Benign=0, Attack=1)
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import (
    TRAIN_DATASETS, TEST_DATASET, DROP_COLUMNS, LABEL_COLUMN,
    TIMESTAMP_COLUMN, IP_COLUMNS, SECONDARY_SAMPLE_RATIO, RANDOM_SEED
)


class DataPreprocessor:
    """Handles all data preprocessing tasks"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_fitted = False
        
    def load_single_csv(self, filepath):
        """Load a single CSV file with error handling"""
        try:
            df = pd.read_csv(filepath, low_memory=False)
            print(f"  ✓ Loaded {filepath}: {len(df)} samples")
            return df
        except Exception as e:
            print(f"  ✗ Error loading {filepath}: {e}")
            return None
    
    def load_dataset_folder(self, folder_path, sample_ratio=1.0):
        """Load all CSV files from a folder"""
        all_data = []
        csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
        
        print(f"\nLoading from: {folder_path}")
        for csv_file in tqdm(csv_files, desc="Loading files"):
            filepath = os.path.join(folder_path, csv_file)
            df = self.load_single_csv(filepath)
            if df is not None:
                # Sample if required
                if sample_ratio < 1.0:
                    df = df.sample(frac=sample_ratio, random_state=RANDOM_SEED)
                all_data.append(df)
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            print(f"  → Total samples: {len(combined)}")
            return combined
        return None
    
    def clean_data(self, df):
        """Clean the dataframe by handling missing and infinite values"""
        # Replace infinities with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Fill NaN with column median for numeric columns
        for col in numeric_cols:
            if df[col].isna().any():
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
        
        return df
    
    def extract_features_and_labels(self, df):
        """Separate features from labels and identifier columns"""
        # Store IP information for graph construction
        ip_info = df[IP_COLUMNS].copy() if all(col in df.columns for col in IP_COLUMNS) else None
        
        # Store timestamp for temporal ordering
        timestamp_info = None
        if TIMESTAMP_COLUMN in df.columns:
            timestamp_info = df[TIMESTAMP_COLUMN].copy()
        
        # Extract labels
        labels = df[LABEL_COLUMN].values if LABEL_COLUMN in df.columns else None
        
        # Drop non-feature columns
        cols_to_drop = [col for col in DROP_COLUMNS if col in df.columns]
        cols_to_drop.append(LABEL_COLUMN)
        feature_df = df.drop(columns=cols_to_drop, errors='ignore')
        
        # Keep only numeric columns
        feature_df = feature_df.select_dtypes(include=[np.number])
        
        # Store feature column names
        if self.feature_columns is None:
            self.feature_columns = feature_df.columns.tolist()
        else:
            # Ensure same columns
            missing_cols = set(self.feature_columns) - set(feature_df.columns)
            for col in missing_cols:
                feature_df[col] = 0
            feature_df = feature_df[self.feature_columns]
        
        return feature_df, labels, ip_info, timestamp_info
    
    def normalize_features(self, features, fit=False):
        """Normalize features using StandardScaler"""
        if fit:
            self.scaler.fit(features)
            self.is_fitted = True
        
        if self.is_fitted:
            normalized = self.scaler.transform(features)
            return normalized
        else:
            raise ValueError("Scaler not fitted. Call with fit=True first.")
    
    def load_training_data(self):
        """Load and preprocess all training data"""
        print("=" * 60)
        print("LOADING TRAINING DATA")
        print("=" * 60)
        
        # Load primary dataset (full)
        primary_df = self.load_dataset_folder(TRAIN_DATASETS["primary"], sample_ratio=1.0)
        
        # Load secondary dataset (sampled)
        secondary_df = self.load_dataset_folder(
            TRAIN_DATASETS["secondary"], 
            sample_ratio=SECONDARY_SAMPLE_RATIO
        )
        
        # Combine datasets
        training_data = []
        if primary_df is not None:
            training_data.append(primary_df)
        if secondary_df is not None:
            training_data.append(secondary_df)
        
        if not training_data:
            raise ValueError("No training data loaded!")
        
        combined_df = pd.concat(training_data, ignore_index=True)
        print(f"\n✓ Combined training data: {len(combined_df)} samples")
        
        # Clean data
        print("\nCleaning data...")
        combined_df = self.clean_data(combined_df)
        
        # Extract features and labels
        print("Extracting features and labels...")
        features, labels, ip_info, timestamps = self.extract_features_and_labels(combined_df)
        
        # Normalize features
        print("Normalizing features...")
        normalized_features = self.normalize_features(features.values, fit=True)
        
        # Convert to dataframe with proper columns
        feature_df = pd.DataFrame(normalized_features, columns=self.feature_columns)
        
        # Add back IP info and labels
        if ip_info is not None:
            feature_df['Src IP'] = ip_info['Src IP'].values
            feature_df['Dst IP'] = ip_info['Dst IP'].values
        if timestamps is not None:
            feature_df['Timestamp'] = timestamps.values
        feature_df['Label'] = labels
        
        # Print class distribution
        benign_count = (labels == 0).sum()
        attack_count = (labels == 1).sum()
        print(f"\nClass Distribution:")
        print(f"  Benign (0): {benign_count} ({100*benign_count/len(labels):.2f}%)")
        print(f"  Attack (1): {attack_count} ({100*attack_count/len(labels):.2f}%)")
        
        return feature_df, self.feature_columns
    
    def load_test_data(self):
        """Load and preprocess test data (unseen)"""
        print("\n" + "=" * 60)
        print("LOADING TEST DATA (UNSEEN)")
        print("=" * 60)
        
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Load training data first!")
        
        test_df = self.load_dataset_folder(TEST_DATASET, sample_ratio=1.0)
        
        if test_df is None:
            raise ValueError("No test data loaded!")
        
        # Clean data
        print("\nCleaning data...")
        test_df = self.clean_data(test_df)
        
        # Extract features and labels
        print("Extracting features and labels...")
        features, labels, ip_info, timestamps = self.extract_features_and_labels(test_df)
        
        # Normalize using fitted scaler
        print("Normalizing features (using training scaler)...")
        normalized_features = self.normalize_features(features.values, fit=False)
        
        # Convert to dataframe
        feature_df = pd.DataFrame(normalized_features, columns=self.feature_columns)
        
        # Add back IP info and labels
        if ip_info is not None:
            feature_df['Src IP'] = ip_info['Src IP'].values
            feature_df['Dst IP'] = ip_info['Dst IP'].values
        if timestamps is not None:
            feature_df['Timestamp'] = timestamps.values
        feature_df['Label'] = labels
        
        # Print class distribution
        benign_count = (labels == 0).sum()
        attack_count = (labels == 1).sum()
        print(f"\nClass Distribution:")
        print(f"  Benign (0): {benign_count} ({100*benign_count/len(labels):.2f}%)")
        print(f"  Attack (1): {attack_count} ({100*attack_count/len(labels):.2f}%)")
        
        return feature_df, self.feature_columns
    
    def save_scaler(self, path):
        """Save the fitted scaler for later use"""
        import joblib
        joblib.dump(self.scaler, path)
        print(f"Scaler saved to {path}")
    
    def load_scaler(self, path):
        """Load a pre-fitted scaler"""
        import joblib
        self.scaler = joblib.load(path)
        self.is_fitted = True
        print(f"Scaler loaded from {path}")


if __name__ == "__main__":
    # Test preprocessing
    preprocessor = DataPreprocessor()
    train_df, feature_cols = preprocessor.load_training_data()
    print(f"\nFeature columns: {len(feature_cols)}")
    print(f"Training data shape: {train_df.shape}")
