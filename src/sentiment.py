# File: src/sentiment.py
# LIGHTWEIGHT VERSION - processes in chunks, saves progress

import pandas as pd
from transformers import pipeline
from pathlib import Path
import torch

def main():
    clean_file = Path("data/processed/reviews_clean.csv")
    if not clean_file.exists():
        print("ERROR: reviews_clean.csv not found.")
        return
    
    print("Loading reviews...")
    df = pd.read_csv(clean_file)
    print(f"Loaded {len(df):,} reviews\n")
    
    # Load model ONCE
    print("Loading DistilBERT model (this takes ~30 seconds)...")
    model = pipeline(
        "sentiment-analysis",
        model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        device=-1  # CPU only
    )
    print("✓ Model loaded\n")
    
    # Process in VERY small chunks
    chunk_size = 50  # Process 50 reviews at a time
    all_predictions = []
    
    print(f"Processing {len(df):,} reviews in chunks of {chunk_size}...")
    
    for i in range(0, len(df), chunk_size):
        chunk = df['text_clean'].iloc[i : i + chunk_size].tolist()
        chunk = [t[:512] for t in chunk]
        
        # Classify this chunk
        preds = model(chunk, truncation=True, max_length=512)
        all_predictions.extend(preds)
        
        # Print progress every chunk
        print(f"  {len(all_predictions):,} / {len(df):,} ✓")
    
    print(f"\n✓ Classification done!\n")
    
    # Add to dataframe
    df['sentiment_label'] = [p['label'].lower() for p in all_predictions]
    df['sentiment_score'] = [p['score'] for p in all_predictions]
    df['sentiment_signed'] = df.apply(
        lambda r: r['sentiment_score'] if r['sentiment_label'] == 'positive'
                  else -r['sentiment_score'],
        axis=1
    )
    
    # Daily aggregation
    df['date'] = pd.to_datetime(df['date'])
    df['date_day'] = df['date'].dt.date
    
    daily = df.groupby('date_day').agg(
        avg_sentiment=('sentiment_signed', 'mean'),
        review_count=('text_clean', 'count'),
        pct_negative=('sentiment_label', lambda x: (x == 'negative').mean() * 100)
    ).reset_index()
    
    # Summary
    print("Sentiment Summary:")
    print(f"  Positive: {(df['sentiment_label']=='positive').mean()*100:.1f}%")
    print(f"  Negative: {(df['sentiment_label']=='negative').mean()*100:.1f}%")
    print(f"  Avg sentiment: {df['sentiment_signed'].mean():+.4f}\n")
    
    # Save
    print("Saving...")
    df.to_csv("data/processed/reviews_with_sentiment.csv", index=False)
    daily.to_csv("data/processed/daily_sentiment.csv", index=False)
    
    print(f"✓ Saved: reviews_with_sentiment.csv")
    print(f"✓ Saved: daily_sentiment.csv")


if __name__ == "__main__":
    main()