# File: src/pipeline_db.py
# Refactored pipeline using PostgreSQL

import pandas as pd
import logging
from database import DatabaseConnection
from datetime import datetime, timedelta
import psycopg2
from psycopg2.extras import RealDictCursor

log = logging.getLogger(__name__)

class PipelineDB:
    """Pipeline that uses PostgreSQL instead of CSV files."""
    
    def __init__(self, db_host, db_user, db_pass, db_name):
        self.db = DatabaseConnection(db_host, db_user, db_pass, db_name)
    
    def collect_reviews(self, app_id: str, days_back: int = 3) -> pd.DataFrame:
        """Stage 1: Collect reviews (same as before)."""
        log.info(f"STAGE 1: Collecting reviews for {app_id}")
        from google_play_scraper import reviews, Sort
        import time
        
        cutoff = datetime.now() - timedelta(days=days_back)
        batch, _ = reviews(app_id, count=500, sort=Sort.NEWEST, lang='en')
        recent = [r for r in batch if r['at'] >= cutoff]
        
        if not recent:
            log.info("  No new reviews found")
            return pd.DataFrame()
        
        df = pd.DataFrame(recent)
        df = df[['reviewId','content','score','at']].copy()
        df.columns = ['review_id','text','rating','date']
        df['app_id'] = app_id
        df['source'] = 'google_play'
        
        log.info(f"  ✓ {len(df):,} new reviews collected")
        return df
    
    def preprocess_reviews(self, df: pd.DataFrame) -> pd.DataFrame:
        """Stage 2: Clean text (same as before)."""
        import re
        
        if df.empty:
            return df
        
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
        
        return df
    
    def classify_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Stage 3: Run sentiment (same as before)."""
        from transformers import pipeline as hf_pipeline
        import torch
        
        if df.empty:
            return df
        
        model = hf_pipeline(
            "sentiment-analysis",
            model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
            device=0 if torch.cuda.is_available() else -1
        )
        
        preds = model(df['text_clean'].tolist(), truncation=True, max_length=512, batch_size=32)
        
        df['sentiment_label'] = [p['label'].lower() for p in preds]
        df['sentiment_score'] = [p['score'] for p in preds]
        df['sentiment_signed'] = df.apply(
            lambda r: r['sentiment_score'] if r['sentiment_label']=='positive'
                      else -r['sentiment_score'], axis=1
        )
        
        return df
    
    def write_to_database(self, df: pd.DataFrame):
        """NEW: Write reviews directly to PostgreSQL instead of CSV."""
        if df.empty:
            return
        
        log.info("STAGE 4: Writing to PostgreSQL")
        
        with self.db.get_connection() as conn:
            with conn.cursor() as cur:
                for _, row in df.iterrows():
                    cur.execute("""
                        INSERT INTO reviews (
                            review_id, app_id, source, rating, text, text_clean,
                            date, sentiment_label, sentiment_score, sentiment_signed
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (review_id) DO UPDATE SET
                            sentiment_label=EXCLUDED.sentiment_label,
                            sentiment_score=EXCLUDED.sentiment_score,
                            sentiment_signed=EXCLUDED.sentiment_signed,
                            updated_at=NOW()
                    """, (
                        row['review_id'], row['app_id'], row['source'],
                        row['rating'], row['text'], row['text_clean'],
                        row['date'], row['sentiment_label'],
                        row['sentiment_score'], row['sentiment_signed']
                    ))
        
        log.info(f"  ✓ {len(df)} reviews written to database")
    
    def update_daily_aggregations(self, app_id: str):
        """Recompute daily sentiment aggregations from raw reviews."""
        log.info("STAGE 5: Updating daily aggregations")
        
        with self.db.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Query raw reviews and aggregate
                cur.execute("""
                    SELECT
                        DATE(date) as date_day,
                        AVG(sentiment_signed) as avg_sentiment,
                        COUNT(*) as review_count,
                        100.0 * SUM(CASE WHEN sentiment_label='negative' THEN 1 ELSE 0 END) / COUNT(*) as pct_negative
                    FROM reviews
                    WHERE app_id = %s
                    GROUP BY DATE(date)
                """, (app_id,))
                
                rows = cur.fetchall()
                
                # Insert or update daily table
                for row in rows:
                    cur.execute("""
                        INSERT INTO daily_sentiment (app_id, date_day, avg_sentiment, review_count, pct_negative)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (app_id, date_day) DO UPDATE SET
                            avg_sentiment=EXCLUDED.avg_sentiment,
                            review_count=EXCLUDED.review_count,
                            pct_negative=EXCLUDED.pct_negative,
                            created_at=NOW()
                    """, (app_id, row['date_day'], row['avg_sentiment'], row['review_count'], row['pct_negative']))
        
        log.info(f"  ✓ Daily aggregations updated")