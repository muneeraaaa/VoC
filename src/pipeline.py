# File: src/pipeline.py
# Full VoC Pipeline — automated execution
# Run once: python src/pipeline.py --app-id com.facebook.katana
# Run on schedule: python src/pipeline.py --app-id com.facebook.katana --schedule

import logging
import argparse
import re
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time
import hashlib
import sys
import io

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
# ─── Logging Setup ───────────────────────────────────────

log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(log_dir / 'pipeline.log'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ─── Stage 1: Collect ───────────────────────────────────

def stage_collect(app_id: str, days_back: int = 3) -> pd.DataFrame:
    """Fetch reviews from the last N days."""
    log.info(f"STAGE 1: Collecting last {days_back} days from {app_id}")
    
    from google_play_scraper import reviews, Sort
    
    cutoff = datetime.now() - timedelta(days=days_back)
    
    try:
        batch, _ = reviews(app_id, count=500, sort=Sort.NEWEST, lang='en')
    except Exception as e:
        log.error(f"Failed to connect to Play Store: {e}")
        return pd.DataFrame()
    
    recent = [r for r in batch if r['at'] >= cutoff]
    
    if not recent:
        log.info("No new reviews found")
        return pd.DataFrame()
    
    df = pd.DataFrame(recent)
    df = df[['reviewId', 'content', 'score', 'at', 'appVersion']].copy()
    df.columns = ['review_id', 'text', 'rating', 'date', 'version']
    df['source'] = 'google_play'
    df['app_id'] = app_id
    
    log.info(f"✓ Collected {len(df)} new reviews")
    return df


# ─── Stage 2: Preprocess ────────────────────────────────

def stage_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize review text."""
    if df.empty:
        return df
    
    log.info("STAGE 2: Preprocessing")
    
    def clean(text):
        if not isinstance(text, str):
            return ""
        text = re.sub(r'http\S+|www\.\S+', '', text)
        text = re.sub(r'&[a-z]+;', ' ', text)
        text = re.sub(r'[^\w\s\.\!\?\,]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip().lower()
    
    df['text_clean'] = df['text'].apply(clean)
    df = df[df['text_clean'].str.len() > 10]
    df['date'] = pd.to_datetime(df['date'])
    
    log.info(f"✓ {len(df)} reviews after cleaning")
    return df


# ─── Stage 3: Sentiment ──────────────────────────────────

def stage_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Run DistilBERT sentiment classification."""
    if df.empty:
        return df
    
    log.info("STAGE 3: Sentiment analysis")
    
    from transformers import pipeline
    import torch
    
    model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=0 if torch.cuda.is_available() else -1
    )
    
    try:
        preds = model(
            df['text_clean'].tolist(),
            truncation=True,
            max_length=512,
            batch_size=16
        )
    except Exception as e:
        log.error(f"Sentiment analysis failed: {e}")
        return df
    
    df['sentiment_label'] = [p['label'].lower() for p in preds]
    df['sentiment_score'] = [p['score'] for p in preds]
    df['sentiment_signed'] = df.apply(
        lambda r: r['sentiment_score'] if r['sentiment_label'] == 'positive'
                  else -r['sentiment_score'],
        axis=1
    )
    
    log.info("✓ Sentiment classified")
    return df


# ─── Stage 4: Update Master ─────────────────────────────

# File: src/pipeline.py
# Replace the stage_update_master function with this:

def stage_update_master(df: pd.DataFrame):
    """Append new daily aggregations to master file."""
    if df.empty:
        return
    
    log.info("STAGE 4: Updating master file")
    
    import time
    
    df['date_day'] = df['date'].dt.date
    new_daily = df.groupby('date_day').agg(
        avg_sentiment=('sentiment_signed', 'mean'),
        review_count=('text_clean', 'count'),
        pct_negative=('sentiment_label', lambda x: (x == 'negative').mean() * 100)
    ).reset_index()
    
    # Convert date_day to string for consistency
    new_daily['date_day'] = new_daily['date_day'].astype(str)
    
    path = Path("data/processed/daily_sentiment.csv")
    
    # Create temp file first
    temp_path = Path("data/processed/daily_sentiment_temp.csv")
    
    try:
        if path.exists():
            existing = pd.read_csv(path)
            # Ensure both have same data type
            existing['date_day'] = existing['date_day'].astype(str)
            new_daily['date_day'] = new_daily['date_day'].astype(str)
            
            combined = pd.concat([existing, new_daily])
            combined = combined.drop_duplicates('date_day', keep='last')
            combined['date_day'] = pd.to_datetime(combined['date_day'])
            combined = combined.sort_values('date_day')
            combined['date_day'] = combined['date_day'].astype(str)
        else:
            combined = new_daily
        
        # Write to temp file first
        combined.to_csv(temp_path, index=False)
        
        # Give the file system time to release the lock
        time.sleep(0.5)
        
        # Replace original with temp
        if path.exists():
            path.unlink()  # Delete old file
        
        temp_path.rename(path)  # Rename temp to original
        
        log.info("Master file updated")
        
    except PermissionError as e:
        log.error(f"File is locked: {e}")
        log.error("Make sure the dashboard is not running and try again")
        # Clean up temp file if it exists
        if temp_path.exists():
            temp_path.unlink()
        raise


# ─── Main Pipeline ──────────────────────────────────────

def run_pipeline(app_id: str):
    """Execute all stages in sequence."""
    log.info("="*70)
    log.info("VoC PIPELINE — START")
    log.info("="*70)
    
    try:
        # Stage 1
        df = stage_collect(app_id, days_back=3)
        if df.empty:
            log.info("No new data to process")
            return
        
        # Stage 2
        df = stage_preprocess(df)
        if df.empty:
            log.error("Preprocessing failed")
            return
        
        # Stage 3
        df = stage_sentiment(df)
        
        # Stage 4
        stage_update_master(df)
        
        log.info("="*70)
        log.info("✓ PIPELINE COMPLETE")
        log.info("="*70)
        
    except Exception as e:
        log.error("="*70)
        log.error(f"✗ PIPELINE FAILED: {e}", exc_info=True)
        log.error("="*70)
        raise


# ─── Command Line Interface ─────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VoC Pipeline")
    parser.add_argument(
        '--app-id',
        default='com.facebook.katana',
        help='Google Play package ID'
    )
    parser.add_argument(
        '--schedule',
        action='store_true',
        help='Run on nightly schedule'
    )
    
    args = parser.parse_args()
    
    if args.schedule:
        log.info("Starting scheduler (nightly at 02:00)")
        log.info("Press CTRL+C to stop")
        
        from apscheduler.schedulers.blocking import BlockingScheduler
        
        scheduler = BlockingScheduler()
        scheduler.add_job(
            run_pipeline,
            'cron',
            args=[args.app_id],
            hour=2,
            minute=0
        )
        
        try:
            scheduler.start()
        except KeyboardInterrupt:
            log.info("Scheduler stopped by user")
    else:
        run_pipeline(args.app_id)