#!/usr/bin/env python
"""Audit script to check actual data availability."""

import pandas as pd
from pathlib import Path

def audit_data():
    results = {}

    # Check manifest
    manifest_path = Path('data/interim/image_manifest.parquet')
    if manifest_path.exists():
        df = pd.read_parquet(manifest_path)
        results['total_records'] = len(df)
        if 'download_status' in df.columns:
            results['downloaded'] = int((df['download_status'] == 'downloaded').sum())
            results['valid'] = int((df['validation_status'] == 'valid').sum())
        results['unique_sites'] = df['site_id'].nunique()
        results['sites'] = df['site_id'].unique().tolist()[:5]
    else:
        results['manifest_exists'] = False

    # Check raw images
    raw_dir = Path('data/raw/images')
    if raw_dir.exists():
        images = list(raw_dir.rglob('*.jpg')) + list(raw_dir.rglob('*.png'))
        results['raw_image_count'] = len(images)
        # Check if any are real images vs test fixtures
        real_images = [img for img in images if 'test' not in str(img).lower()]
        results['potential_real_images'] = len(real_images)
    else:
        results['raw_images_dir'] = 'not found'

    # Check pixel features
    pixel_path = Path('data/features/pixel_features.parquet')
    if pixel_path.exists():
        pf = pd.read_parquet(pixel_path)
        results['pixel_feature_count'] = len(pf)
    else:
        results['pixel_features'] = 'not found'

    # Check CLIP features
    clip_path = Path('data/features/clip_features.parquet')
    if clip_path.exists():
        cf = pd.read_parquet(clip_path)
        results['clip_feature_count'] = len(cf)
        if 'embedding' in cf.columns and len(cf) > 0:
            first_emb = cf.iloc[0]['embedding']
            if isinstance(first_emb, list):
                results['embedding_dim'] = len(first_emb)
    else:
        results['clip_features'] = 'not found'

    # Check human ratings
    ratings_path = Path('data/labels/human_ratings.csv')
    if ratings_path.exists():
        ratings = pd.read_csv(ratings_path)
        results['rating_count'] = len(ratings)
        if 'rating' in ratings.columns:
            results['rating_distribution'] = ratings['rating'].value_counts().sort_index().to_dict()
    else:
        results['human_ratings'] = 'not found'

    return results

if __name__ == '__main__':
    import json
    audit = audit_data()
    print(json.dumps(audit, indent=2, default=str))