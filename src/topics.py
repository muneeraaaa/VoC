# File: src/topics.py
# Fixed version with memory optimization

import pandas as pd
from pathlib import Path
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer


def main():
    """
    Run BERTopic on negative reviews to discover complaint themes.
    Optimized for 8GB RAM systems.
    """
    
    # Load reviews with sentiment labels
    sent_file = Path("data/processed/reviews_with_sentiment.csv")
    if not sent_file.exists():
        print("ERROR: reviews_with_sentiment.csv not found.")
        print("Please run sentiment.py first.")
        return
    
    df = pd.read_csv(sent_file)
    
    # Focus on negative reviews
    neg_df = df[df['sentiment_label'] == 'negative'].copy()
    
    print(f"Found {len(neg_df):,} negative reviews")
    
    # ─── MEMORY OPTIMIZATION: Sample if too many ───────────
    # UMAP + HDBSCAN on 24k vectors needs lots of RAM
    # Sample to 5k for stability on 8GB systems
    
    if len(neg_df) > 5000:
        print(f"Sampling 5,000 reviews for memory efficiency (had {len(neg_df):,})")
        neg_df = neg_df.sample(n=5000, random_state=42)
    
    docs = neg_df['text_clean'].tolist()
    
    print(f"\nRunning BERTopic on {len(docs):,} negative reviews...")
    print("(This may take 3-5 minutes on first run)")
    
    # 1. Embedding model
    print("  → Loading embedding model...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # 2. UMAP with reduced parameters for 8GB RAM
    print("  → Configuring UMAP...")
    umap_model = UMAP(
        n_neighbors=10,       # Reduced from 15
        n_components=5,
        min_dist=0.0,
        metric='cosine',
        random_state=42,
        n_epochs=200,         # Fewer epochs = faster
        low_memory=True       # IMPORTANT: Enable low memory mode
    )
    
    # 3. HDBSCAN
    print("  → Configuring HDBSCAN...")
    hdbscan_model = HDBSCAN(
        min_cluster_size=15,  # Reduced from 25
        metric='euclidean',
        cluster_selection_method='eom'
    )
    
    # 4. Vectorizer
    vectorizer = CountVectorizer(
        stop_words='english',
        ngram_range=(1, 2),
        min_df=3              # Reduced from 5
    )
    
    # 5. Run BERTopic
    print("  → Running BERTopic (this takes a few minutes)...")
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        top_n_words=10,
        verbose=False
    )
    
    try:
        topics, probs = topic_model.fit_transform(docs)
        neg_df['topic'] = topics
        neg_df['topic_prob'] = probs
    except MemoryError as e:
        print(f"\n✗ Memory error: {e}")
        print("Reducing sample size and retrying...")
        
        # Sample even smaller
        neg_df = neg_df.sample(n=2000, random_state=42)
        docs = neg_df['text_clean'].tolist()
        
        print(f"Retrying with {len(docs):,} reviews...")
        topics, probs = topic_model.fit_transform(docs)
        neg_df['topic'] = topics
        neg_df['topic_prob'] = probs
    
    # ─── Inspect topics ────────────────────────────────────
    
    print(f"\n✓ Topic modeling complete!\n")
    
    topic_info = topic_model.get_topic_info()
    num_topics = len(topic_info[topic_info.Topic != -1])
    print(f"Discovered {num_topics} topics:\n")
    
    for _, row in topic_info[topic_info.Topic != -1].iterrows():
        words = topic_model.get_topic(row.Topic)
        kws = ", ".join([w[0] for w in words[:6]])
        print(f"  Topic {row.Topic:2d}  ({row.Count:4d} reviews)  →  {kws}")
    
    outlier_count = len(neg_df[neg_df['topic'] == -1])
    if outlier_count > 0:
        print(f"  Topic -1  ({outlier_count:4d} reviews)  →  [outliers]\n")
    
    # ─── Save results ──────────────────────────────────────
    
    Path("data/processed").mkdir(exist_ok=True)
    
    neg_df.to_csv("data/processed/reviews_with_topics.csv", index=False)
    topic_model.save("data/processed/bertopic_model")
    
    print(f"✓ Saved: data/processed/reviews_with_topics.csv ({len(neg_df):,} reviews)")
    print(f"✓ Saved: data/processed/bertopic_model/")
    print(f"\nNote: Analyzed {len(neg_df):,} out of ~55k reviews due to memory constraints")
    print("This is still statistically valid for discovering complaint themes")
    

if __name__ == "__main__":
    main()