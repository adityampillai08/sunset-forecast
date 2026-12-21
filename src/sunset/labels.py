"""Label generation and validation for sunset quality prediction.

This module joins pixel-based features, CLIP embeddings, and human ratings
to create the final training labels. It implements the consensus approach
where 60 images are held out as a validation set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sunset.pixel_features import PixelFeatureRecord, compute_pixel_score
from sunset.clip_features import CLIPFeatureRecord

logger = logging.getLogger(__name__)


@dataclass
class LabelRecord:
    """Final training label record combining all signals."""
    image_id: str
    site_id: str
    date: datetime          # Local date (date of sunset)
    timestamp: datetime     # Full timestamp (timezone-aware)
    original_filename: str
    local_path: str

    # Human rating (1-5, NaN if not rated)
    human_rating: float = np.nan

    # Pixel-based score (0-1)
    pixel_score: float = np.nan

    # CLIP embedding
    clip_embedding: List[float] = None

    # Model info
    clip_model_name: str = ""
    clip_model_version: str = ""

    # Quality flags
    quality_flags: Dict[str, bool] = None

    # Split assignment
    split: str = "train"    # "train", "val", "test"

    def __post_init__(self):
        if self.clip_embedding is None:
            self.clip_embedding = []
        if self.quality_flags is None:
            self.quality_flags = {}

    def has_human_rating(self) -> bool:
        return not np.isnan(self.human_rating)

    def has_pixel_score(self) -> bool:
        return not np.isnan(self.pixel_score)

    def has_clip_embedding(self) -> bool:
        return len(self.clip_embedding) > 0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "LabelRecord":
        return cls(**d)


@dataclass
class LabelConfig:
    """Configuration for label generation."""
    # Number of images to hold out for validation
    val_holdout_count: int = 60

    # Random seed for reproducible splits
    random_seed: int = 42

    # Rating threshold for positive class (1-5 scale)
    positive_threshold: int = 4

    # Minimum human ratings required for training
    min_human_ratings: int = 50

    # Whether to use site-stratified split
    stratify_by_site: bool = True


def load_pixel_features(path: Path) -> pd.DataFrame:
    """Load pixel features from Parquet."""
    if not path.exists():
        logger.warning(f"Pixel features not found: {path}")
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_clip_features(path: Path) -> pd.DataFrame:
    """Load CLIP features from Parquet."""
    if not path.exists():
        logger.warning(f"CLIP features not found: {path}")
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_human_ratings(path: Path) -> pd.DataFrame:
    """Load human ratings from CSV."""
    if not path.exists():
        logger.warning(f"Human ratings not found: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    # Ensure required columns
    required = ['image_id', 'rating']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    return df


def load_image_manifest(path: Path) -> pd.DataFrame:
    """Load image manifest from Parquet."""
    if not path.exists():
        logger.warning(f"Image manifest not found: {path}")
        return pd.DataFrame()
    return pd.read_parquet(path)


def join_features(
    manifest: pd.DataFrame,
    pixel_features: pd.DataFrame,
    clip_features: pd.DataFrame,
    human_ratings: pd.DataFrame,
) -> pd.DataFrame:
    """Join all feature sources on image_id.

    Args:
        manifest: Image manifest with metadata
        pixel_features: Pixel features (from pixel_features.py)
        clip_features: CLIP features (from clip_features.py)
        human_ratings: Human ratings (from rate_images.py)

    Returns:
        Combined DataFrame with all features
    """
    # Start with manifest
    df = manifest.copy()

    # Merge pixel features
    if not pixel_features.empty:
        # Select relevant columns from pixel features (exclude metadata that's already in manifest)
        exclude_cols = {'site_id', 'original_timestamp', 'original_filename', 'local_path', 'image_id'}
        pixel_cols = [c for c in pixel_features.columns if c not in exclude_cols]
        df = df.merge(
            pixel_features[['image_id'] + pixel_cols],
            on='image_id',
            how='left',
            suffixes=('', '_pixel')
        )

    # Merge CLIP features
    if not clip_features.empty:
        clip_cols = [c for c in clip_features.columns if c not in exclude_cols]
        df = df.merge(
            clip_features[['image_id'] + clip_cols],
            on='image_id',
            how='left',
            suffixes=('', '_clip')
        )

    # Merge human ratings
    if not human_ratings.empty:
        df = df.merge(
            human_ratings[['image_id', 'rating']],
            on='image_id',
            how='left',
            suffixes=('', '_human')
        )
        df = df.rename(columns={'rating': 'human_rating'})

    return df


def assign_splits(
    df: pd.DataFrame,
    config: LabelConfig,
    validation_image_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Assign train/val/test splits.

    If validation_image_ids is provided, use those for validation.
    Otherwise, randomly sample val_holdout_count images.

    Args:
        df: Combined feature DataFrame
        config: LabelConfig
        validation_image_ids: Optional pre-selected validation image IDs

    Returns:
        DataFrame with 'split' column added
    """
    df = df.copy()

    # Only split images that have human ratings
    rated = df[df['human_rating'].notna()].copy()
    unrated = df[df['human_rating'].isna()].copy()

    if len(rated) < config.min_human_ratings:
        logger.warning(f"Only {len(rated)} human ratings, less than minimum {config.min_human_ratings}")

    if validation_image_ids:
        # Use provided validation set
        val_mask = rated['image_id'].isin(validation_image_ids)
        rated.loc[val_mask, 'split'] = 'val'
        rated.loc[~val_mask, 'split'] = 'train'
    else:
        # Random stratified split
        if config.stratify_by_site and 'site_id' in rated.columns:
            # Stratify by site and rating bin
            rated['rating_bin'] = pd.cut(rated['human_rating'], bins=[0, 2, 3, 4, 5], labels=[1, 2, 3, 4])
            try:
                train_idx, val_idx = train_test_split(
                    rated.index,
                    test_size=min(config.val_holdout_count, len(rated) // 5),
                    random_state=config.random_seed,
                    stratify=rated[['site_id', 'rating_bin']].apply(tuple, axis=1)
                )
            except ValueError:
                # Fallback if stratification fails
                train_idx, val_idx = train_test_split(
                    rated.index,
                    test_size=min(config.val_holdout_count, len(rated) // 5),
                    random_state=config.random_seed,
                )
            rated.loc[train_idx, 'split'] = 'train'
            rated.loc[val_idx, 'split'] = 'val'
            rated = rated.drop(columns=['rating_bin'])
        else:
            # Simple random split
            n_val = min(config.val_holdout_count, len(rated) // 5)
            val_idx = rated.sample(n=n_val, random_state=config.random_seed).index
            rated.loc[val_idx, 'split'] = 'val'
            rated.loc[~rated.index.isin(val_idx), 'split'] = 'train'

    # Unrated images go to training (for semi-supervised) or are excluded
    unrated['split'] = 'train'

    # Combine
    result = pd.concat([rated, unrated], ignore_index=True)

    # Sort by date for time-based consistency
    if 'timestamp' in result.columns:
        result = result.sort_values('timestamp').reset_index(drop=True)

    return result


def create_label_records(df: pd.DataFrame) -> List[LabelRecord]:
    """Convert combined DataFrame to list of LabelRecord objects."""
    records = []
    for _, row in df.iterrows():
        # Extract CLIP embedding if present
        clip_emb = []
        if 'embedding' in row and isinstance(row['embedding'], (list, np.ndarray)):
            clip_emb = list(row['embedding'])

        # Build quality flags
        quality_flags = {}
        for flag in ['mask_missing', 'image_corrupted', 'insufficient_sky_pixels',
                     'mask_missing_clip', 'image_corrupted_clip', 'insufficient_sky_pixels_clip']:
            if flag in row:
                quality_flags[flag] = bool(row[flag])

        # Parse timestamps
        timestamp = row.get('original_timestamp')
        if isinstance(timestamp, str):
            from dateutil.parser import isoparse
            timestamp = isoparse(timestamp)

        date = timestamp.date() if timestamp else None

        record = LabelRecord(
            image_id=row['image_id'],
            site_id=row.get('site_id', ''),
            date=date,
            timestamp=timestamp,
            original_filename=row.get('original_filename', ''),
            local_path=row.get('local_path', ''),
            human_rating=row.get('human_rating', np.nan),
            pixel_score=row.get('pixel_score', np.nan),
            clip_embedding=clip_emb,
            clip_model_name=row.get('model_name', ''),
            clip_model_version=row.get('model_version', ''),
            quality_flags=quality_flags,
            split=row.get('split', 'train'),
        )
        records.append(record)

    return records


def compute_label_agreement(df: pd.DataFrame) -> Dict[str, float]:
    """Compute agreement between pixel score and human rating.

    Args:
        df: DataFrame with 'human_rating' and 'pixel_score' columns

    Returns:
        Dictionary with agreement metrics
    """
    valid = df.dropna(subset=['human_rating', 'pixel_score'])
    if len(valid) < 2:
        return {'error': 'Insufficient data for agreement'}

    # Convert human rating 1-5 to 0-1 scale
    human_norm = (valid['human_rating'] - 1) / 4

    # Correlation
    pearson = valid['human_rating'].corr(valid['pixel_score'])
    spearman = valid['human_rating'].corr(valid['pixel_score'], method='spearman')

    # Classification agreement (threshold at 4/5 for human, 0.5 for pixel)
    human_pos = (valid['human_rating'] >= 4).astype(int)
    pixel_pos = (valid['pixel_score'] >= 0.5).astype(int)

    accuracy = (human_pos == pixel_pos).mean()
    precision = (human_pos & pixel_pos).sum() / pixel_pos.sum() if pixel_pos.sum() > 0 else 0
    recall = (human_pos & pixel_pos).sum() / human_pos.sum() if human_pos.sum() > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'n_samples': len(valid),
        'pearson_correlation': float(pearson),
        'spearman_correlation': float(spearman),
        'classification_accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
    }


def compute_clip_agreement(df: pd.DataFrame) -> Dict[str, float]:
    """Compute agreement between CLIP similarity to prototypes and human rating.

    Args:
        df: DataFrame with 'human_rating' and 'embedding' columns

    Returns:
        Dictionary with agreement metrics
    """
    valid = df.dropna(subset=['human_rating', 'embedding'])
    if len(valid) < 2:
        return {'error': 'Insufficient data for CLIP agreement'}

    # Use mean embedding of high-rated (4-5) images as positive prototype
    high_rated = valid[valid['human_rating'] >= 4]
    low_rated = valid[valid['human_rating'] <= 2]

    if len(high_rated) == 0 or len(low_rated) == 0:
        return {'error': 'Need both high and low rated images'}

    pos_proto = np.mean(np.stack(high_rated['embedding'].values), axis=0)
    neg_proto = np.mean(np.stack(low_rated['embedding'].values), axis=0)

    # Compute similarities
    sims_pos = []
    sims_neg = []
    for _, row in valid.iterrows():
        emb = np.array(row['embedding'])
        sim_pos = np.dot(emb, pos_proto) / (np.linalg.norm(emb) * np.linalg.norm(pos_proto) + 1e-8)
        sim_neg = np.dot(emb, neg_proto) / (np.linalg.norm(emb) * np.linalg.norm(neg_proto) + 1e-8)
        sims_pos.append(sim_pos)
        sims_neg.append(sim_neg)

    valid = valid.copy()
    valid['clip_sim_pos'] = sims_pos
    valid['clip_sim_neg'] = sims_neg
    valid['clip_score'] = (valid['clip_sim_pos'] - valid['clip_sim_neg'] + 1) / 2  # Normalize to 0-1

    # Correlations
    pearson = valid['human_rating'].corr(valid['clip_score'])
    spearman = valid['human_rating'].corr(valid['clip_score'], method='spearman')

    return {
        'n_samples': len(valid),
        'pearson_correlation': float(pearson),
        'spearman_correlation': float(spearman),
    }


def select_validation_set(
    df: pd.DataFrame,
    config: LabelConfig,
) -> List[str]:
    """Select validation set using stratified sampling.

    Returns list of image_ids for validation.
    """
    rated = df[df['human_rating'].notna()].copy()
    if len(rated) <= config.val_holdout_count:
        return rated['image_id'].tolist()

    # Stratify by site and rating
    rated['rating_bin'] = pd.cut(rated['human_rating'], bins=[0, 2, 3, 4, 5], labels=[1, 2, 3, 4])

    try:
        _, val_idx = train_test_split(
            rated.index,
            test_size=config.val_holdout_count,
            random_state=config.random_seed,
            stratify=rated[['site_id', 'rating_bin']].apply(tuple, axis=1)
        )
    except ValueError:
        val_idx = rated.sample(n=config.val_holdout_count, random_state=config.random_seed).index

    return rated.loc[val_idx, 'image_id'].tolist()


def build_label_table(
    manifest_path: Path,
    pixel_features_path: Path,
    clip_features_path: Path,
    human_ratings_path: Path,
    output_path: Path,
    config: Optional[LabelConfig] = None,
    validation_image_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build the final label table joining all sources.

    Args:
        manifest_path: Path to image manifest Parquet
        pixel_features_path: Path to pixel features Parquet
        clip_features_path: Path to CLIP features Parquet
        human_ratings_path: Path to human ratings CSV
        output_path: Path to save label table Parquet
        config: LabelConfig
        validation_image_ids: Pre-selected validation set

    Returns:
        Final label table DataFrame
    """
    if config is None:
        config = LabelConfig()

    logger.info("Loading data sources...")
    manifest = load_image_manifest(manifest_path)
    pixel_features = load_pixel_features(pixel_features_path)
    clip_features = load_clip_features(clip_features_path)
    human_ratings = load_human_ratings(human_ratings_path)

    logger.info(f"Manifest: {len(manifest)} images")
    logger.info(f"Pixel features: {len(pixel_features)} images")
    logger.info(f"CLIP features: {len(clip_features)} images")
    logger.info(f"Human ratings: {len(human_ratings)} images")

    # Join features
    logger.info("Joining features...")
    combined = join_features(manifest, pixel_features, clip_features, human_ratings)

    # Compute pixel score if pixel features exist
    if 'pixel_score' not in combined.columns and not pixel_features.empty:
        logger.info("Computing pixel scores...")
        from sunset.pixel_features import PixelFeatureRecord
        scores = []
        for _, row in combined.iterrows():
            # Reconstruct PixelFeatureRecord from row
            pixel_cols = [c for c in combined.columns if c in PixelFeatureRecord.__dataclass_fields__]
            if pixel_cols:
                record = PixelFeatureRecord(
                    image_id=row['image_id'],
                    site_id=row.get('site_id', ''),
                    original_timestamp=row.get('original_timestamp'),
                    original_filename=row.get('original_filename', ''),
                    local_path=row.get('local_path', ''),
                )
                for col in pixel_cols:
                    if col in row and not pd.isna(row[col]):
                        setattr(record, col, row[col])
                scores.append(compute_pixel_score(record))
            else:
                scores.append(np.nan)
        combined['pixel_score'] = scores

    # Assign splits
    logger.info("Assigning train/val splits...")
    if validation_image_ids is None:
        validation_image_ids = select_validation_set(combined, config)
        logger.info(f"Selected {len(validation_image_ids)} validation images")

    combined = assign_splits(combined, config, validation_image_ids)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, index=False)
    logger.info(f"Saved label table to {output_path} ({len(combined)} rows)")

    # Print agreement metrics
    agreement = compute_label_agreement(combined)
    logger.info(f"Pixel-Human agreement: {agreement}")

    clip_agreement = compute_clip_agreement(combined)
    logger.info(f"CLIP-Human agreement: {clip_agreement}")

    # Print split counts
    split_counts = combined['split'].value_counts()
    logger.info(f"Split counts: {split_counts.to_dict()}")

    return combined


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test with mock data
    from datetime import datetime, timezone
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Create mock manifest
        manifest = pd.DataFrame({
            'image_id': [f'img_{i:03d}' for i in range(100)],
            'site_id': ['test'] * 100,
            'original_timestamp': [datetime(2024, 6, 21, 20, 30, tzinfo=timezone.utc) for _ in range(100)],
            'original_filename': [f'img_{i:03d}.jpg' for i in range(100)],
            'local_path': [f'/fake/path/img_{i:03d}.jpg' for i in range(100)],
        })
        manifest.to_parquet(tmp / 'manifest.parquet')

        # Create mock pixel features
        pixel = pd.DataFrame({
            'image_id': [f'img_{i:03d}' for i in range(100)],
            'pixel_score': np.random.rand(100),
        })
        pixel.to_parquet(tmp / 'pixel.parquet')

        # Create mock CLIP features
        clip = pd.DataFrame({
            'image_id': [f'img_{i:03d}' for i in range(100)],
            'embedding': [list(np.random.randn(512)) for _ in range(100)],
            'model_name': 'ViT-B-32',
            'model_version': 'openai',
        })
        clip.to_parquet(tmp / 'clip.parquet')

        # Create mock human ratings (only 30 rated)
        ratings = pd.DataFrame({
            'image_id': [f'img_{i:03d}' for i in range(30)],
            'rating': np.random.randint(1, 6, 30),
        })
        ratings.to_csv(tmp / 'ratings.csv', index=False)

        # Build labels
        config = LabelConfig(val_holdout_count=10)
        labels = build_label_table(
            manifest_path=tmp / 'manifest.parquet',
            pixel_features_path=tmp / 'pixel.parquet',
            clip_features_path=tmp / 'clip.parquet',
            human_ratings_path=tmp / 'ratings.csv',
            output_path=tmp / 'labels.parquet',
            config=config,
        )

        print(f"Built label table with {len(labels)} rows")
        print(f"Splits: {labels['split'].value_counts().to_dict()}")
        print(f"Human rated: {labels['human_rating'].notna().sum()}")
        print(f"Has pixel score: {labels['pixel_score'].notna().sum()}")
        print(f"Has CLIP embedding: {labels['embedding'].apply(len).gt(0).sum()}")