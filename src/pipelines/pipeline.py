from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    to_timestamp, to_date, log1p, col, count, sum as spark_sum,
    avg, countDistinct, date_format, date_trunc, hour, dayofweek,
    least, lit, when, isnan, isnull, max as spark_max
)
from pyspark.sql.types import DoubleType, IntegerType
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

from src.config import FraudDetectionConfig
from src.data.data_saver import FraudDataSaver
from src.transforms.features import FraudDetectionFeatureEngine
from src.models.model import FraudDetectionScorer

class FraudDetectionWorkflow:
    """
    Main workflow class that orchestrates the entire fraud detection process
    """
    
    def __init__(self, spark_df: DataFrame, config: FraudDetectionConfig = FraudDetectionConfig()):
        """
        Initialize the complete fraud detection workflow
        
        Args:
            spark_df: Input Spark DataFrame
        """
        self.spark_df = spark_df
        self.config = config
        self.feature_engine = None
        self.scorer = None
        self.results = {}
    
    def run_feature_engineering(self):
        """Run the complete feature engineering pipeline"""
        try:
            self.feature_engine = FraudDetectionFeatureEngine(self.spark_df, self.config)
            
            # Run feature engineering steps
            self.feature_engine.general_feature_engineering()
            self.feature_engine.compute_common_features()
            self.feature_engine.prepare_cashier_client_group()
            self.feature_engine.compute_daily_client_behavior()
            
            logger.info("Feature engineering pipeline completed")
            return self
            
        except Exception as e:
            logger.error(f"Error in feature engineering pipeline: {str(e)}")
            raise
    
    def run_scoring(self):
        """Run the scoring pipeline"""
        try:
            if self.feature_engine is None:
                raise ValueError("Feature engineering must be run first")
            
            feature_data = self.feature_engine.get_feature_engineered_data()
            self.scorer = FraudDetectionScorer(feature_data, self.config)
            
            daily_behavior_df = feature_data['daily_stats_with_count']
            scored_df = self.scorer.compute_client_behavior_suspicion(daily_behavior_df)

            self.results['suspicious_client_behavior_cases'] = scored_df.orderBy("behavior_suspicion_score", ascending=False)

            logger.info("Scored DataFrame preview:")
            # scored_df.show()
            
            logger.info("Scoring pipeline initialized")
            return self
            
        except Exception as e:
            logger.error(f"Error in scoring pipeline: {str(e)}")
            raise
    
    
    def detect_suspicious_cases(self, **kwargs) -> DataFrame:
        """
        Detect suspicious cases using the scoring engine
        
        Args:
            **kwargs: Parameters for suspicious case detection
            
        Returns:
            DataFrame with suspicious cases
        """
        try:
            if self.scorer is None:
                raise ValueError("Scoring pipeline must be initialized first")
            
            suspicious_cases = self.scorer.get_suspicious_cases(**kwargs)
            self.results['account_cashier_suspicious_list'] = suspicious_cases
            
            return suspicious_cases
            
        except Exception as e:
            logger.error(f"Error detecting suspicious cases: {str(e)}")
            raise
    
    def run_complete_analysis(self, **detection_params):
        """
        Run the complete fraud detection analysis - Unity Catalog version
        
        Args:
            **detection_params: Parameters for detection
            
        Returns:
            Dictionary with all results
        """
        try:
            # Run feature engineering
            self.run_feature_engineering()
            
            # Run scoring
            self.run_scoring()
            
            # Detect suspicious cases
            suspicious_cases = self.detect_suspicious_cases(**detection_params)
            
            # Store results
            self.results.update({
                'feature_data': self.feature_engine.get_feature_engineered_data(),
                'client_features': self.feature_engine.client_features(),
                'cashier_features': self.feature_engine.cashier_features()
            })

            saver = FraudDataSaver(self.spark_df.sparkSession, self.config)
            saved_tables = saver.save(self.results)
            self.results["saved_tables"] = saved_tables

            logger.info("Complete fraud detection analysis finished and results saved to Unity Catalog")
            return self.results
            
        except Exception as e:
            logger.error(f"Error in feature engineering pipeline: {str(e)}")
            raise
    
    def run_scoring(self):
        """Run the scoring pipeline"""
        try:
            if self.feature_engine is None:
                raise ValueError("Feature engineering must be run first")
            
            feature_data = self.feature_engine.get_feature_engineered_data()
            self.scorer = FraudDetectionScorer(feature_data, self.config)
            
            daily_behavior_df = feature_data['daily_stats_with_count']
            scored_df = self.scorer.compute_client_behavior_suspicion(daily_behavior_df)

            self.results['suspicious_client_behavior_cases'] = scored_df.orderBy("behavior_suspicion_score", ascending=False)

            logger.info("Scored DataFrame preview:")
            # scored_df.show()
            
            logger.info("Scoring pipeline initialized")
            return self
            
        except Exception as e:
            logger.error(f"Error in scoring pipeline: {str(e)}")
            raise
    
    
    def detect_suspicious_cases(self, **kwargs) -> DataFrame:
        """
        Detect suspicious cases using the scoring engine
        
        Args:
            **kwargs: Parameters for suspicious case detection
            
        Returns:
            DataFrame with suspicious cases
        """
        try:
            if self.scorer is None:
                raise ValueError("Scoring pipeline must be initialized first")
            
            suspicious_cases = self.scorer.get_suspicious_cases(**kwargs)
            self.results['account_cashier_suspicious_list'] = suspicious_cases
            
            return suspicious_cases
            
        except Exception as e:
            logger.error(f"Error detecting suspicious cases: {str(e)}")
            raise
    
    def run_complete_analysis(self, **detection_params):
        """
        Run the complete fraud detection analysis - Unity Catalog version
        
        Args:
            **detection_params: Parameters for detection
            
        Returns:
            Dictionary with all results
        """
        try:
            # Run feature engineering
            self.run_feature_engineering()
            
            # Run scoring
            self.run_scoring()
            
            # Detect suspicious cases
            suspicious_cases = self.detect_suspicious_cases(**detection_params)
            
            # Store results
            self.results.update({
                'feature_data': self.feature_engine.get_feature_engineered_data(),
                'client_features': self.feature_engine.client_features(),
                'cashier_features': self.feature_engine.cashier_features()
            })

            # ✅ Save results to Unity Catalog (replaced DBFS CSV)
            catalog_name = "data_science_dev"
            schema_name = "fraud_detection_fid"
            full_schema = f"{catalog_name}.{schema_name}"
            
            # Create schema if not exists
            spark.sql(f"CREATE SCHEMA IF NOT EXISTS {full_schema}")
            
            # Save account_cashier_suspicious_list
          

            # create a timestamp string (e.g. 2025_11_09_18_00)
            timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")

            # Save account_cashier_suspicious_list
            if 'account_cashier_suspicious_list' in self.results:
                table_name = f"{full_schema}.weekly_account_cashier_suspicious_list_{timestamp}"
                self.results['account_cashier_suspicious_list'] \
                    .write \
                    .mode("overwrite") \
                    .option("overwriteSchema", "true") \
                    .saveAsTable(table_name)
                logger.info(f"✅ Saved {table_name}")

            # Save suspicious_client_behavior_cases
            if 'suspicious_client_behavior_cases' in self.results:
                table_name = f"{full_schema}.weekly_suspicious_client_behavior_cases_{timestamp}"
                self.results['suspicious_client_behavior_cases'] \
                    .write \
                    .mode("overwrite") \
                    .option("overwriteSchema", "true") \
                    .saveAsTable(table_name)
                logger.info(f"✅ Saved {table_name}")

            
            logger.info("Complete fraud detection analysis finished and results saved to Unity Catalog")
            return self.results
            
        except Exception as e:
            logger.error(f"Error in complete analysis: {str(e)}")
            raise

# COMMAND ----------