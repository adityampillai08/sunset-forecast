import pandas as pd

df = pd.read_parquet('data/interim/image_manifest.parquet')
print('Total rows in manifest:', len(df))
print('Rows by window_valid value:')
print(df['window_valid'].value_counts())
print()
print('Rows with non-null sha256:', df['sha256'].notna().sum())
print('Rows with non-null source_url:', df['source_url'].notna().sum())

print()
print('All rows:')
for _, row in df.iterrows():
    print(f"  {row['original_filename']}: window_valid={row['window_valid']}, sha256={'present' if pd.notna(row.get('sha256')) else 'null'}, source_url={'present' if pd.notna(row.get('source_url')) else 'null'}")