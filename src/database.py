# File: src/database.py
# Database connection and schema management

import os
import psycopg2
from psycopg2.extras import RealDictCursor
from contextlib import contextmanager

class DatabaseConnection:
    """Handle PostgreSQL connections with context manager."""
    
    def __init__(self, host, user, password, database, port=5432):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.port = port
    
    @contextmanager
    def get_connection(self):
        """Yield a database connection."""
        conn = psycopg2.connect(
            host=self.host,
            user=self.user,
            password=self.password,
            database=self.database,
            port=self.port
        )
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def create_schema(self):
        """Create tables if they don't exist."""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Reviews table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS reviews (
                        review_id VARCHAR(255) PRIMARY KEY,
                        app_id VARCHAR(255) NOT NULL,
                        source VARCHAR(50) NOT NULL,
                        rating INTEGER CHECK (rating >= 1 AND rating <= 5),
                        text TEXT NOT NULL,
                        text_clean TEXT,
                        date TIMESTAMP NOT NULL,
                        sentiment_label VARCHAR(20),
                        sentiment_score FLOAT,
                        sentiment_signed FLOAT,
                        topic INTEGER,
                        topic_prob FLOAT,
                        created_at TIMESTAMP DEFAULT NOW(),
                        updated_at TIMESTAMP DEFAULT NOW()
                    );
                """)
                
                # Daily aggregations table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS daily_sentiment (
                        id SERIAL PRIMARY KEY,
                        app_id VARCHAR(255) NOT NULL,
                        date_day DATE NOT NULL,
                        avg_sentiment FLOAT,
                        review_count INTEGER,
                        pct_negative FLOAT,
                        created_at TIMESTAMP DEFAULT NOW(),
                        UNIQUE(app_id, date_day)
                    );
                """)
                
                # Incident log table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS incidents (
                        id SERIAL PRIMARY KEY,
                        date TIMESTAMP NOT NULL,
                        type VARCHAR(255) NOT NULL,
                        severity INTEGER CHECK (severity >= 1 AND severity <= 5),
                        duration_hours FLOAT,
                        created_at TIMESTAMP DEFAULT NOW()
                    );
                """)
                
                # Create indices for performance
                cur.execute("CREATE INDEX IF NOT EXISTS idx_reviews_date ON reviews(date);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_sentiment(date_day);")
                
                print("✓ Database schema created")