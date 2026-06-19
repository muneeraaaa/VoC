
# File: src/lambda_handler.py
# This is what AWS Lambda calls when your function is triggered

import json
import os
import logging
from pipeline_db import PipelineDB

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def handler(event, context):
    """
    Lambda handler function.
    Called automatically by AWS Lambda on a schedule.
    
    event: CloudWatch Events trigger
    context: Lambda runtime context
    """
    
    log.info("Lambda function triggered")
    
    # Get database credentials from environment variables
    db_host = os.environ.get('DB_HOST')
    db_user = os.environ.get('DB_USER')
    db_pass = os.environ.get('DB_PASSWORD')
    db_name = os.environ.get('DB_NAME')
    app_id = os.environ.get('APP_ID', 'com.whatsapp')
    
    if not all([db_host, db_user, db_pass, db_name]):
        return {
            'statusCode': 500,
            'body': json.dumps('Missing database credentials in environment variables')
        }
    
    try:
        # Initialize pipeline with database connection
        pipeline = PipelineDB(db_host, db_user, db_pass, db_name)
        
        # Run all stages
        df = pipeline.collect_reviews(app_id, days_back=3)
        if df.empty:
            log.info("No new reviews to process")
            return {
                'statusCode': 200,
                'body': json.dumps('No new reviews')
            }
        
        df = pipeline.preprocess_reviews(df)
        df = pipeline.classify_sentiment(df)
        pipeline.write_to_database(df)
        pipeline.update_daily_aggregations(app_id)
        
        log.info("✓ Pipeline execution complete")
        
        return {
            'statusCode': 200,
            'body': json.dumps(f'Successfully processed {len(df)} reviews')
        }
    
    except Exception as e:
        log.error(f"Pipeline failed: {e}", exc_info=True)
        return {
            'statusCode': 500,
            'body': json.dumps(f'Pipeline failed: {str(e)}')
        }
