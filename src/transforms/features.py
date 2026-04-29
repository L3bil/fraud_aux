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

class FraudDetectionFeatureEngine:
    """
    First class: Feature Engineering and Selection
    
    This class handles:
    - General feature engineering (time-based, mathematical transformations)
    - Client and cashier specific features
    - Feature selection methods (mutual information, variance, correlation)
    - Preparation of data for suspicious score calculation
    """

    def __init__(self, spark_df: DataFrame, config: FraudDetectionConfig = FraudDetectionConfig()):
        """
        Initialize the feature engineering pipeline
        
        Args:
            spark_df: Input Spark DataFrame containing transaction data
        """
        self.df = spark_df
        self.config = config
        # self.behviour_client = None
        self.df_general = None
        self.tx_client = None
        self.points_client = None
        self.tx_cashier = None
        self.cashier_registers = None
        self.group = None
        self.selected_features = []
        
        # Validate required columns
        self._validate_input_data()
    
    def _validate_input_data(self):
        """Validate that required columns exist in the input DataFrame"""
        required_columns = [
            'created_at', 'total_amount_ttc', 'balance', 'client_id', 
            'cashier_id', 'gold_id', 'cash_register_id'
        ]
        
        existing_columns = self.df.columns
        missing_columns = [col for col in required_columns if col not in existing_columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        logger.info("Input data validation passed")
    
    def general_feature_engineering(self):
        """
        Create general features including time-based and mathematical transformations
        
        Returns:
            self: For method chaining
        """
        try:
            df = self.df.withColumn("created_at", to_timestamp("created_at"))
            
            # Time-based features
            df = df.withColumn("hour", hour("created_at"))
            df = df.withColumn("day_of_week", dayofweek("created_at"))
            df = df.withColumn("is_weekend", col("day_of_week").isin([1, 7]).cast("int"))
            df = df.withColumn("date", to_date("created_at"))
            df = df.withColumn("week", date_format("created_at", "W"))
            df = df.withColumn("week_start", F.to_date(F.date_trunc("week", "created_at")))
            df = df.withColumn("2_day_bin", date_trunc("2 days", "created_at"))
            df = df.withColumn("date_only", date_format("created_at", "yyyy-MM-dd"))
            
            # Mathematical transformations
            df = df.withColumn("log_amount", 
                              when(col("total_amount_ttc") > 0, log1p("total_amount_ttc"))
                              .otherwise(0.0))
            df = df.withColumn("log_points", 
                              when(col("balance") > 0, log1p("balance"))
                              .otherwise(0.0))
            
            # Handle null values
            df = df.fillna({
                'total_amount_ttc': 0.0,
                'balance': 0.0,
                'hour': 0,
                'day_of_week': 1,
                'is_weekend': 0
            })
            
            self.df_general = df
            logger.info("General feature engineering completed")
            return self
            
        except Exception as e:
            logger.error(f"Error in general feature engineering: {str(e)}")
            raise
    
    def client_features(self) -> DataFrame:
        """
        Generate client-specific aggregated features
        
        Returns:
            DataFrame with client-level features
        """
        try:
            df = self.df_general or self.df
            
            client_features = df.groupBy("client_id").agg(
                count("*").alias("total_tx"),
                avg("balance").alias("avg_points"),
                spark_sum("balance").alias("total_points"),
                avg("total_amount_ttc").alias("avg_amount"),
                spark_sum("total_amount_ttc").alias("total_amount"),
                countDistinct("cashier_id").alias("unique_cashiers"),
                countDistinct("gold_id").alias("unique_stores"),
                countDistinct("cash_register_id").alias("unique_registers"),
                # Additional risk indicators
                F.stddev("total_amount_ttc").alias("amount_std"),
                F.max("total_amount_ttc").alias("max_amount"),
                F.min("total_amount_ttc").alias("min_amount")
            )
            
            # Add derived features
            client_features = client_features.withColumn(
                "amount_variance_ratio",
                col("amount_std") / (col("avg_amount") + 1)
            )
            
            logger.info("Client features generated successfully")
            return client_features
            
        except Exception as e:
            logger.error(f"Error generating client features: {str(e)}")
            raise
    
    def cashier_features(self) -> DataFrame:
        """
        Generate cashier-specific aggregated features
        
        Returns:
            DataFrame with cashier-level features
        """
        try:
            df = self.df_general or self.df
            
            cashier_features = df.groupBy("cashier_id").agg(
                count("*").alias("nb_tx"),
                spark_sum("total_amount_ttc").alias("sum_amount"),
                spark_sum("balance").alias("sum_points"),
                countDistinct("client_id").alias("unique_clients"),
                countDistinct("cash_register_id").alias("unique_registers"),
                # Additional features
                avg("total_amount_ttc").alias("avg_amount_per_tx"),
                F.stddev("total_amount_ttc").alias("amount_std"),
                countDistinct("date").alias("active_days")
            )
            
            # Add derived features
            cashier_features = cashier_features.withColumn(
                "avg_clients_per_day",
                col("unique_clients") / (col("active_days") + 1)
            )
            
            logger.info("Cashier features generated successfully")
            return cashier_features
            
        except Exception as e:
            logger.error(f"Error generating cashier features: {str(e)}")
            raise
    
    def compute_common_features(self):

     
        """
        Compute common aggregations used across different scenarios
        
        Returns:
            self: For method chaining
        """
        try:
            df = self.df_general or self.df
            if "date" not in df.columns:
               df = df.withColumn("date", F.to_date("created_at"))
            
            self.tx_client = df.groupBy("client_id").agg(
                count("cash_register_id").alias("total_transactions_by_client"),
                F.max("created_at").alias("date")    
            )
            
            self.points_client = df.groupBy("client_id").agg(
                spark_sum("balance").alias("total_points_by_client")
            )
            
            self.tx_cashier = df.groupBy("cashier_id").agg(
                count("*").alias("total_transactions_effectue_by_cashier")
            )
            
            self.cashier_registers = df.groupBy("cashier_id").agg(
                countDistinct("cash_register_id").alias("n_registers")
            )
            
            logger.info("Common features computed successfully")
            return self
            
        except Exception as e:
            logger.error(f"Error computing common features: {str(e)}")
            raise
    
    def prepare_cashier_client_group(self):
        """
        Prepare cashier-client relationship features for fraud detection
        
        Returns:
            self: For method chaining
        """
        try:
            df = self.df_general or self.df
            
            # Get cashiers with multiple registers
            multi_cashiers = self.cashier_registers.filter(F.col("n_registers") >= self.config.min_cashier_registers).select("cashier_id")
            multi_cashier_ids = [row['cashier_id'] for row in multi_cashiers.collect()]
            
            if not multi_cashier_ids:
                logger.warning("No cashiers with multiple registers found")
                self.group = df.limit(0)  # Empty DataFrame with same schema
                return self
            
            # Filter for multi-register cashiers with valid client_id
            df_multi = df.filter(
                (col("cashier_id").isin(multi_cashier_ids)) & 
                col("client_id").isNotNull()
            )
            
            # Calculate total account appearances per client
            total_account_counts = df_multi.groupBy("client_id").agg(
                count("*").alias("total_account_appearances")
            )
            
            # Group by cashier-client pairs
            group = df_multi.groupBy("cashier_id", "client_id").agg(
                count("cash_register_id").alias("cashier_account_appearances"),
                countDistinct("cash_register_id").alias("registers_with_account")
            )
            
            # Join with cashier register counts
            group = group.join(
                self.cashier_registers.withColumnRenamed("cashier_id", "c_id"),
                group.cashier_id == col("c_id"),
                "left"
            ).drop("c_id")
            
            # Calculate derived features
            group = group.withColumn(
                "register_coverage",
                col("registers_with_account") / col("n_registers")
            )
            
            group = group.join(total_account_counts, on="client_id", how="left")
            group = group.withColumn(
                "cashier_exclusivity",
                col("cashier_account_appearances") / col("total_account_appearances")
            )
            
            self.group = group
            logger.info("Cashier-client group prepared successfully")
            return self
            
        except Exception as e:
            logger.error(f"Error preparing cashier-client group: {str(e)}")
            raise
    

 
    def compute_daily_client_behavior(self, global_points_avg=None, global_amount_avg=None)-> DataFrame:
        """
        Compute daily client behavior features and count how many days a client shows suspicious behavior.
        """
        df = self.df_general or self.df
    
        # Ensure we have the date column
        if "date" not in df.columns:
            df = df.withColumn("date", F.to_date("created_at"))
    
        # 1. Calculate daily stats per client
        daily_stats = df.groupBy("client_id", "date").agg(
            F.count("*").alias("nb_tx_day"),
            F.sum("balance").alias("sum_points_day"),
            F.sum("total_amount_ttc").alias("sum_amount_day"),
            F.min("created_at").alias("first_tx"),
            F.max("created_at").alias("last_tx"),
            F.countDistinct("cashier_id").alias("unique_cashiers"),
            F.countDistinct("gold_id").alias("unique_magasin")
        )
    
        # 2. Duration between first and last transaction
        daily_stats = daily_stats.withColumn(
            "duration_between_tx_min",
            (F.unix_timestamp("last_tx") - F.unix_timestamp("first_tx")) / 60
        )
    
        # 3. Compute global thresholds if not provided
        if global_points_avg is None:
            global_points_avg = daily_stats.select(F.avg("sum_points_day")).first()[0]
        if global_amount_avg is None:
            global_amount_avg = daily_stats.select(F.avg("sum_amount_day")).first()[0]
    
        # 4. Filter suspicious daily behaviors
        daily_stats = daily_stats.filter(
            (F.col("nb_tx_day") >= self.config.min_transactions_per_day) &
            (F.col("sum_points_day") >= global_points_avg) &
            (F.col("sum_amount_day") >= global_amount_avg)
        )
    
        # 5. Count number of suspicious days per client
        suspicious_counts = daily_stats.groupBy("client_id") \
            .agg(F.count("*").alias("days_with_suspicious_behavior"))

        daily_stats_with_count =  daily_stats.join(
        suspicious_counts,
        on="client_id",
        how="left"
    )
        # Optional: you can store this too
        self.daily_client_behavior = daily_stats_with_count
        self.suspicious_behavior_counts = suspicious_counts
    
        return  daily_stats_with_count


    def select_features_by_mutual_info(self, pandas_df: pd.DataFrame, 
                                     label_col: Optional[str] = None, 
                                     k: int = 10) -> List[str]:
        """
        Select top-k features based on mutual information with respect to label_col
        
        Args:
            pandas_df: Input pandas DataFrame
            label_col: Name of the label column
            k: Number of top features to select
            
        Returns:
            List of selected feature names
        """
        try:
            df_numeric = pandas_df.select_dtypes(include=[np.number])
            
            if label_col is None or label_col not in df_numeric.columns:
                logger.warning("Mutual information requires a valid numerical label column")
                return df_numeric.columns.tolist()
            
            X = df_numeric.drop(columns=[label_col])
            y = df_numeric[label_col]
            
            # Handle missing values
            X = X.fillna(X.median())
            
            mi = mutual_info_classif(X, y, discrete_features='auto', random_state=42)
            mi_scores = pd.Series(mi, index=X.columns).sort_values(ascending=False)
            
            selected_features = list(mi_scores.head(k).index)
            logger.info(f"Selected {len(selected_features)} features by mutual information")
            
            return selected_features
            
        except Exception as e:
            logger.error(f"Error in mutual information feature selection: {str(e)}")
            return pandas_df.select_dtypes(include=[np.number]).columns.tolist()
    
    def select_features_by_variance(self, pandas_df: pd.DataFrame, 
                                  threshold: float = 0.01) -> List[str]:
        """
        Remove features with variance below the given threshold
        
        Args:
            pandas_df: Input pandas DataFrame
            threshold: Variance threshold
            
        Returns:
            List of selected feature names
        """
        try:
            df_numeric = pandas_df.select_dtypes(include=[np.number])
            df_numeric = df_numeric.fillna(df_numeric.median())
            
            selector = VarianceThreshold(threshold=threshold)
            selector.fit(df_numeric)
            selected_cols = df_numeric.columns[selector.get_support()]
            
            logger.info(f"Selected {len(selected_cols)} features by variance threshold")
            return list(selected_cols)
            
        except Exception as e:
            logger.error(f"Error in variance-based feature selection: {str(e)}")
            return pandas_df.select_dtypes(include=[np.number]).columns.tolist()
    
    def select_features_by_correlation(self, pandas_df: pd.DataFrame, 
                                     threshold: float = 0.85) -> List[str]:
        """
        Remove one feature from pairs that have correlation above the threshold
        
        Args:
            pandas_df: Input pandas DataFrame
            threshold: Correlation threshold
            
        Returns:
            List of selected feature names
        """
        try:
            df_numeric = pandas_df.select_dtypes(include=[np.number])
            df_numeric = df_numeric.fillna(df_numeric.median())
            
            corr_matrix = df_numeric.corr().abs()
            upper_tri = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            
            to_drop = [
                column for column in upper_tri.columns 
                if any(upper_tri[column] > threshold)
            ]
            
            selected_cols = [col for col in df_numeric.columns if col not in to_drop]
            
            logger.info(f"Removed {len(to_drop)} highly correlated features")
            return selected_cols
            
        except Exception as e:
            logger.error(f"Error in correlation-based feature selection: {str(e)}")
            return pandas_df.select_dtypes(include=[np.number]).columns.tolist()
    
    def get_feature_engineered_data(self) -> Dict[str, DataFrame]:
        """
        Get all feature-engineered datasets
        
        Returns:
            Dictionary containing all processed datasets
        """
        return {
            'daily_stats_with_count': self.daily_client_behavior,
            'df_general': self.df_general,
            'tx_client': self.tx_client,
            'points_client': self.points_client,
            'tx_cashier': self.tx_cashier,
            'cashier_registers': self.cashier_registers,
            'group': self.group
        }
    def compute_client_behavior_suspicion(self, daily_behavior_df, 
                                    tx_weight=0.3, cashier_weight=0.25, 
                                    magasin_weight=0.25, duration_weight=0.2):
        
        """
        Compute suspicious scores for client behavior patterns
        Args:
            daily_behavior_df: DataFrame with daily client behavior features
            tx_weight: Weight for transaction count
            cashier_weight: Weight for unique cashiers
            magasin_weight: Weight for unique stores
            duration_weight: Weight for transaction duration
        """
         
        df = daily_behavior_df
        # Calculate statistics for normalization
        stats = df.select(
            F.max("nb_tx_day").alias("max_tx"),
            F.max("unique_cashiers").alias("max_cashiers"),
            F.max("unique_magasin").alias("max_magasin"),
            F.max("duration_between_tx_min").alias("max_duration")
        ).collect()[0]
        # Normalize features
        df_normalized = df.withColumn(
            "tx_score", 
            F.col("nb_tx_day") / F.lit(max(stats["max_tx"], 1))
        ).withColumn(
            "cashier_score", 
            F.col("unique_cashiers") / F.lit(max(stats["max_cashiers"], 1))
        ).withColumn(
            "magasin_score", 
            F.col("unique_magasin") / F.lit(max(stats["max_magasin"], 1))
        ).withColumn(
            "duration_score",
            F.when(F.col("duration_between_tx_min") == 0, 0.0)
            .otherwise(F.col("duration_between_tx_min") / F.lit(max(stats["max_duration"], 1)))
        )
        # Calculate weighted suspicious score
        df_scored = df_normalized.withColumn(   
            "behavior_suspicion_score",
            (
                F.col("tx_score") * tx_weight +
                F.col("cashier_score") * cashier_weight +
                F.col("magasin_score") * magasin_weight +
                F.col("duration_score") * duration_weight
            ).cast("double")
        )
        return df_scored   

# COMMAND ----------
