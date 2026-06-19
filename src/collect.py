# File: src/collect.py
# Simplified version — Google Play only (no App Store dependency issues)

import time
import pandas as pd
from google_play_scraper import reviews, Sort
from datetime import datetime
from pathlib import Path


def scrape_play_store(app_id: str, target_count: int = 2000) -> pd.DataFrame:
    """
    Collects reviews from Google Play Store.
    
    Parameters:
    -----------
    app_id : str
        Package name found in the Play Store URL
        Example: com.whatsapp
        Find it at: https://play.google.com/store/apps/details?id=XXX
        
    target_count : int
        How many reviews to collect (default 2000)
    """
    print(f"Scraping {target_count} reviews from Google Play Store for '{app_id}'")
    all_reviews = []
    continuation_token = None

    while len(all_reviews) < target_count:
        batch, continuation_token = reviews(
            app_id,
            lang='en',
            country='us',
            sort=Sort.NEWEST,
            count=1000,
            continuation_token=continuation_token
        )
        
        if not batch:
            print("No more reviews available")
            break

        all_reviews.extend(batch)
        print(f"  ✓ {len(all_reviews)} reviews collected...")
        time.sleep(1)  

    df = pd.DataFrame(all_reviews)
    
    # Extract only the columns we need
    df = df[['reviewId', 'content', 'score', 'at', 'appVersion']]
    df.columns = ['review_id', 'text', 'rating', 'date', 'version']
    df['source'] = 'google_play'
    df['app_id'] = app_id
    
    return df


def main():
    """
    Collect reviews from Google Play Store.
    App Store scraping skipped due to library compatibility issues.
    """
    PLAY_ID = "com.facebook.katana" 
    
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    play_df = scrape_play_store(PLAY_ID, target_count=10000)
    
    combined = play_df
    
    # Save with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"data/raw/reviews_{timestamp}.csv"
    combined.to_csv(filename, index=False)
    
    # Print summary
    print("\n" + "=" * 70)
    print("Collection Complete!")
    print("=" * 70)
    print(f"Total reviews collected : {len(combined):,}")
    print(f"Source                  : Google Play Store")
    print(f"Saved to                : {filename}")
    print(f"Date range              : {combined['date'].min()} to {combined['date'].max()}")
    print("=" * 70)
    
    return combined


if __name__ == "__main__":
    main()