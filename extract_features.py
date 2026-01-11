"""
Feature Extraction Script for Multimodal Fusion.

Loads multimodal_aligned_dataset.csv and generates:
1. Tweet embeddings (SentenceTransformer)
2. Satellite damage features (normalized)
3. Emotion one-hot vectors
4. Sentiment scores
5. Damage severity labels
6. Train/val/test splits (stratified)

All features cached as .npy files for fast loading during training.
"""

import os
import sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')
from config import (
    DATA_PATH, FEATURES_DIR, EMOTION_CATEGORIES,
    SENTENCE_TRANSFORMER_MODEL, EMBEDDING_BATCH_SIZE,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED
)
from utils import set_seed, create_dirs

print("="*80)
print(" "*20 + "FEATURE EXTRACTION FOR MULTIMODAL FUSION")
print("="*80)

# ==========================================
# SETUP
# ==========================================

set_seed(RANDOM_SEED)
create_dirs([FEATURES_DIR])

print(f"\nConfiguration:")
print(f"  Data path: {DATA_PATH}")
print(f"  Output directory: {FEATURES_DIR}")
print(f"  SentenceTransformer model: {SENTENCE_TRANSFORMER_MODEL}")
print(f"  Random seed: {RANDOM_SEED}")
print(f"  Train/Val/Test split: {TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")

# ==========================================
# LOAD DATA
# ==========================================

print("\n" + "-"*80)
print("STEP 1: Loading Dataset")
print("-"*80)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} records from {DATA_PATH}")

print(f"\nColumns: {list(df.columns)}")

# Check for required columns (use actual column names from dataset)
required_cols = ['tweet_text', 'primary_emotion', 'sentiment_neg', 'sentiment_neu',
                'sentiment_pos', 'sentiment_compound', 'damage_severity_proxy',
                'no_damage_pct_satellite', 'minor_damage_pct_satellite',
                'major_damage_pct_satellite', 'destroyed_pct_satellite']

missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    print(f"\nERROR: Missing required columns: {missing_cols}")
    print(f"Available columns: {list(df.columns)}")
    sys.exit(1)

# ==========================================
# PREPARE LABELS
# ==========================================

print("\n" + "-"*80)
print("STEP 2: Preparing Labels")
print("-"*80)

# Map damage severity to numeric labels (use damage_severity_proxy column)
damage_map = {'Low': 0, 'Moderate': 1, 'High': 2}
df['damage_label'] = df['damage_severity_proxy'].map(damage_map)

# Check for unmapped values
if df['damage_label'].isna().any():
    print("WARNING: Some damage_severity_proxy values could not be mapped")
    print(df[df['damage_label'].isna()]['damage_severity_proxy'].value_counts())
    df = df.dropna(subset=['damage_label'])

df['damage_label'] = df['damage_label'].astype(int)

print(f"\nDamage label distribution:")
label_counts = df['damage_label'].value_counts().sort_index()
for label, count in label_counts.items():
    label_name = [k for k, v in damage_map.items() if v == label][0]
    pct = count / len(df) * 100
    print(f"  {label} ({label_name}): {count:,} ({pct:.1f}%)")

# ==========================================
# GENERATE TWEET EMBEDDINGS
# ==========================================

print("\n" + "-"*80)
print("STEP 3: Generating Tweet Embeddings")
print("-"*80)

print(f"Loading SentenceTransformer model: {SENTENCE_TRANSFORMER_MODEL}")
embedding_model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)

# Clean tweet text
df['tweet_text_clean'] = df['tweet_text'].fillna('').astype(str)

print(f"\nEmbedding {len(df)} tweets in batches of {EMBEDDING_BATCH_SIZE}...")
embeddings = embedding_model.encode(
    df['tweet_text_clean'].tolist(),
    batch_size=EMBEDDING_BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True
)

print(f"Embeddings shape: {embeddings.shape}")
print(f"Embedding dimension: {embeddings.shape[1]}")

# ==========================================
# PREPARE SATELLITE FEATURES
# ==========================================

print("\n" + "-"*80)
print("STEP 4: Preparing Satellite Features")
print("-"*80)

satellite_cols = [
    'no_damage_pct_satellite',
    'minor_damage_pct_satellite',
    'major_damage_pct_satellite',
    'destroyed_pct_satellite'
]

satellite_features = df[satellite_cols].values
print(f"Satellite features shape: {satellite_features.shape}")

# Normalize satellite features (min-max scaling to [0, 1])
scaler = MinMaxScaler()
satellite_features_normalized = scaler.fit_transform(satellite_features)

print(f"\nSatellite feature statistics (normalized):")
print(f"  Mean: {satellite_features_normalized.mean(axis=0)}")
print(f"  Std:  {satellite_features_normalized.std(axis=0)}")
print(f"  Min:  {satellite_features_normalized.min(axis=0)}")
print(f"  Max:  {satellite_features_normalized.max(axis=0)}")

# ==========================================
# PREPARE EMOTION FEATURES
# ==========================================

print("\n" + "-"*80)
print("STEP 5: Preparing Emotion Features (One-Hot)")
print("-"*80)

print(f"Emotion categories: {EMOTION_CATEGORIES}")

# One-hot encode emotions
emotion_onehot = np.zeros((len(df), len(EMOTION_CATEGORIES)))

for i, emotion in enumerate(df['primary_emotion']):
    if emotion in EMOTION_CATEGORIES:
        idx = EMOTION_CATEGORIES.index(emotion)
        emotion_onehot[i, idx] = 1
    else:
        print(f"WARNING: Unknown emotion '{emotion}' at row {i}")

print(f"Emotion one-hot shape: {emotion_onehot.shape}")

# Check emotion distribution
emotion_dist = df['primary_emotion'].value_counts()
print(f"\nEmotion distribution:")
for emotion in EMOTION_CATEGORIES:
    count = emotion_dist.get(emotion, 0)
    pct = count / len(df) * 100
    print(f"  {emotion:<12}: {count:>5} ({pct:>5.1f}%)")

# ==========================================
# PREPARE SENTIMENT FEATURES
# ==========================================

print("\n" + "-"*80)
print("STEP 6: Preparing Sentiment Features")
print("-"*80)

sentiment_cols = ['sentiment_neg', 'sentiment_neu', 'sentiment_pos', 'sentiment_compound']
sentiment_features = df[sentiment_cols].values

print(f"Sentiment features shape: {sentiment_features.shape}")
print(f"\nSentiment feature statistics:")
for i, col in enumerate(sentiment_cols):
    print(f"  {col:<20}: mean={sentiment_features[:, i].mean():.4f}, "
          f"std={sentiment_features[:, i].std():.4f}, "
          f"range=[{sentiment_features[:, i].min():.4f}, {sentiment_features[:, i].max():.4f}]")

# ==========================================
# CREATE TRAIN/VAL/TEST SPLITS
# ==========================================

print("\n" + "-"*80)
print("STEP 7: Creating Train/Val/Test Splits")
print("-"*80)

labels = df['damage_label'].values
indices = np.arange(len(df))

# First split: train vs (val + test)
train_indices, temp_indices = train_test_split(
    indices,
    test_size=(VAL_RATIO + TEST_RATIO),
    stratify=labels,
    random_state=RANDOM_SEED
)

# Second split: val vs test
temp_labels = labels[temp_indices]
val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
    stratify=temp_labels,
    random_state=RANDOM_SEED
)

print(f"\nSplit sizes:")
print(f"  Train: {len(train_indices):,} ({len(train_indices)/len(df)*100:.1f}%)")
print(f"  Val:   {len(val_indices):,} ({len(val_indices)/len(df)*100:.1f}%)")
print(f"  Test:  {len(test_indices):,} ({len(test_indices)/len(df)*100:.1f}%)")
print(f"  Total: {len(df):,}")

# Check stratification
print(f"\nClass distribution in splits:")
for split_name, split_indices in [('Train', train_indices), ('Val', val_indices), ('Test', test_indices)]:
    split_labels = labels[split_indices]
    print(f"\n  {split_name}:")
    for label in range(3):
        count = (split_labels == label).sum()
        pct = count / len(split_labels) * 100
        label_name = [k for k, v in damage_map.items() if v == label][0]
        print(f"    {label} ({label_name}): {count:>4} ({pct:>5.1f}%)")

# ==========================================
# SAVE FEATURES
# ==========================================

print("\n" + "-"*80)
print("STEP 8: Saving Features")
print("-"*80)

# Save all features
feature_files = {
    'embeddings.npy': embeddings,
    'satellite.npy': satellite_features_normalized,
    'emotion.npy': emotion_onehot,
    'sentiment.npy': sentiment_features,
    'labels.npy': labels,
    'train_indices.npy': train_indices,
    'val_indices.npy': val_indices,
    'test_indices.npy': test_indices,
}

for filename, data in feature_files.items():
    filepath = os.path.join(FEATURES_DIR, filename)
    np.save(filepath, data)
    print(f"  Saved {filepath} (shape: {data.shape})")

# Save feature metadata
metadata = {
    'n_samples': len(df),
    'n_train': len(train_indices),
    'n_val': len(val_indices),
    'n_test': len(test_indices),
    'embedding_dim': embeddings.shape[1],
    'satellite_dim': satellite_features_normalized.shape[1],
    'emotion_dim': emotion_onehot.shape[1],
    'sentiment_dim': sentiment_features.shape[1],
    'full_input_dim': (embeddings.shape[1] + satellite_features_normalized.shape[1] +
                       emotion_onehot.shape[1] + sentiment_features.shape[1]),
    'num_classes': 3,
    'class_names': ['Low', 'Moderate', 'High'],
    'class_distribution': {
        'Low': int((labels == 0).sum()),
        'Moderate': int((labels == 1).sum()),
        'High': int((labels == 2).sum())
    },
    'random_seed': RANDOM_SEED
}

import json
metadata_path = os.path.join(FEATURES_DIR, 'metadata.json')
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n  Saved {metadata_path}")

# ==========================================
# SUMMARY
# ==========================================

print("\n" + "="*80)
print("FEATURE EXTRACTION COMPLETE")
print("="*80)

print(f"\nFeature dimensions:")
print(f"  Tweet embeddings: {embeddings.shape[1]}")
print(f"  Satellite:        {satellite_features_normalized.shape[1]}")
print(f"  Emotion:          {emotion_onehot.shape[1]}")
print(f"  Sentiment:        {sentiment_features.shape[1]}")
print(f"  TOTAL:            {metadata['full_input_dim']}")

print(f"\nDataset splits:")
print(f"  Train: {metadata['n_train']:,}")
print(f"  Val:   {metadata['n_val']:,}")
print(f"  Test:  {metadata['n_test']:,}")

print(f"\nOutput directory: {FEATURES_DIR}")
print(f"Total files saved: {len(feature_files) + 1}")

print("\n" + "="*80)
print("Next step: Run train_early_fusion.py to train the model")
print("="*80)
