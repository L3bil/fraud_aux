# Databricks notebook source
# MAGIC %md
# MAGIC # Import  all  libraries  

# COMMAND ----------

import pandas as pd
from datetime import timedelta
from pyspark.sql import functions as F
from pyspark.sql.functions import to_timestamp, to_date, log1p
from sklearn.feature_selection import mutual_info_classif , VarianceThreshold
import pandas as pd
import numpy as np
from  pyspark.sql  import DataFrame
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.functions import (
    to_timestamp, to_date, log1p, col, count, sum as spark_sum,
    avg, countDistinct, date_format, date_trunc, hour, dayofweek,
    least, lit, when, isnan, isnull
)
from pyspark.sql.types import DoubleType, IntegerType
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold
from sklearn.preprocessing import StandardScaler
from typing import List, Optional, Dict, Any
import logging
from pyspark.sql.functions import count, sum as spark_sum, max as spark_max, countDistinct
import pyspark.sql.functions as F
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Weekly detection configuration

# COMMAND ----------

class FraudDetectionConfig:
    """Centralized thresholds for the weekly fraud detection run."""

    detection_window = "WEEKLY"

    # Cashier-client pair rules
    register_coverage_threshold = 0.7
    cashier_exclusivity_threshold = 0.8
    min_cashier_account_appearances = 3
    min_cashier_registers = 2

    # Daily client behavior rules
    min_transactions_per_day = 3

    # Scoring rule
    min_suspicion_score = 0.7


# COMMAND ----------

# MAGIC %md
# MAGIC # Data  

# COMMAND ----------

query = f"""
SELECT   
  clt.card_code,
  rpt.client_id,
  rpt.id AS ticket_id,
  rpt.created_at,
  rpt.balance,
  rpt.cash_register_id,
  rpt.cashier_id,
  rpt.total_amount_ttc,
  str.gold_id,
  str.name
FROM lbv_prod.loyalty.receipt rpt
LEFT JOIN lbv_prod.loyalty.client_view clt
  ON rpt.client_id = clt.id
LEFT JOIN lbv_prod.loyalty.store str
  ON rpt.store_id = str.id
WHERE rpt.created_at >= date_sub(current_date(), 7)
  AND rpt.created_at < current_date()
;
"""

data = spark.sql(query)

# COMMAND ----------

data.display()

# COMMAND ----------

# from pyspark.sql.functions import col, udf
# from pyspark.sql.types import StringType

# def transform_id(id):
#     parts = id.split('-')
#     reordered_parts = [parts[i] for i in [4, 3, 0, 2, 1]]
#     return ''.join(reordered_parts)

# transform_id_udf = udf(transform_id, StringType())

# transformed_data = data.withColumn('transformed_ticket_id', transform_id_udf(col('ticket_id')))\
#            .withColumn('transformed_client_id', transform_id_udf(col('client_id')))





# transformed_data.display()




# selected_data = transformed_data.select(
#     transformed_data.transformed_client_id.alias("client_id"),
#     transformed_data.transformed_ticket_id.alias("ticket_id"),
#     transformed_data.created_at,
#     transformed_data.balance,
#     transformed_data.cash_register_id,
#     transformed_data.cashier_id,
#     transformed_data.total_amount_ttc,
#     transformed_data.gold_id,
#     transformed_data.name
# )



# selected_data.display()

# COMMAND ----------

# MAGIC %md
# MAGIC # Transformation  
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ## rules based 

# COMMAND ----------

# MAGIC %md
# MAGIC ### features engineering

# COMMAND ----------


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

# MAGIC %md
# MAGIC ### suspicious scoring 

# COMMAND ----------

class FraudDetectionScorer:
    """
    Second class: Suspicious Score Calculation
    
    This class handles:
    - Computing suspicion scores for different fraud scenarios
    - Identifying suspicious cases based on business rules
    - Custom scoring algorithms for specific fraud patterns
    """
    
    def __init__(self, feature_data: Dict[str, DataFrame], config: FraudDetectionConfig = FraudDetectionConfig()):
        """
        Initialize the scoring engine with feature-engineered data
        
        Args:
            feature_data: Dictionary containing feature-engineered datasets
        """
        self.config = config
        # self.behviour_client = feature_data.get('behviour_client')
        self.daily_stats_with_count = feature_data.get('daily_stats_with_count')
        self.df_general = feature_data.get('df_general')
        self.tx_client = feature_data.get('tx_client')
        self.points_client = feature_data.get('points_client')
        self.tx_cashier = feature_data.get('tx_cashier')
        self.cashier_registers = feature_data.get('cashier_registers')
        self.group = feature_data.get('group')
        
        self._validate_inputs()
    
    def _validate_inputs(self):
        """Validate that all required datasets are available"""
        required_datasets = ['daily_stats_with_count',
            'df_general', 'tx_client', 'points_client', 
            'tx_cashier', 'cashier_registers', 'group'
        ]
        
        missing_datasets = [
            name for name in required_datasets 
            if getattr(self, name) is None
        ]
        
        if missing_datasets:
            raise ValueError(f"Missing required datasets: {missing_datasets}")
        
        logger.info("Scorer input validation passed")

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

    
    def compute_suspicion_score(self) -> DataFrame:
        """
        Compute suspicion scores for cashier-client pairs
        
        Returns:
            DataFrame with suspicion scores
        """
        try:
            if self.group is None:
                raise ValueError("Group data is required for suspicion score computation")
            
            df = self.group
            
            # Join with aggregated features
            df = df.join(self.tx_client, on="client_id", how="left")
            df = df.join(self.tx_cashier, on="cashier_id", how="left")
            df = df.join(self.points_client, on="client_id", how="left")
            
            # Calculate normalized points
            total_points_sum = self.points_client.agg(
                spark_sum("total_points_by_client")
            ).collect()[0][0]
            
            if total_points_sum is None or total_points_sum == 0:
                total_points_sum = 1.0  # Avoid division by zero
            
            df = df.withColumn(
                "normalized_points",
                col("total_points_by_client") / lit(total_points_sum)
            )
            
            # Calculate transaction ratio (capped at 1.0)
            df = df.withColumn(
                "transaction_ratio",
                least(
                    col("total_transactions_by_client") / 
                    col("total_transactions_effectue_by_cashier"),
                    lit(1.0)
                )
            )
            
            # Compute final suspicion score
            df = df.withColumn(
                "suspicion_score",
                (
                    col("register_coverage") +
                    col("cashier_exclusivity") +
                    col("transaction_ratio") +
                    col("normalized_points")
                ) / 4.0
            )
            
            logger.info("Suspicion scores computed successfully")
            return df
            
        except Exception as e:
            logger.error(f"Error computing suspicion scores: {str(e)}")
            raise
    
    def get_suspicious_cases(self, register_coverage_threshold: Optional[float] = None,
                           cashier_exclusivity_threshold: Optional[float] = None,
                           min_appearances: Optional[int] = None,
                           min_suspicion_score: Optional[float] = None) -> DataFrame:
        """
        Get cases that meet suspicious criteria
        
        Args:
            register_coverage_threshold: Minimum register coverage threshold
            cashier_exclusivity_threshold: Minimum cashier exclusivity threshold
            min_appearances: Minimum number of appearances
            
        Returns:
            DataFrame with suspicious cases ordered by suspicion score
        """
        register_coverage_threshold = register_coverage_threshold if register_coverage_threshold is not None else self.config.register_coverage_threshold
        cashier_exclusivity_threshold = cashier_exclusivity_threshold if cashier_exclusivity_threshold is not None else self.config.cashier_exclusivity_threshold
        min_appearances = min_appearances if min_appearances is not None else self.config.min_cashier_account_appearances
        min_suspicion_score = min_suspicion_score if min_suspicion_score is not None else self.config.min_suspicion_score

        try:
            df = self.compute_suspicion_score()
            
            suspicious_cases = df.filter(
                (col("register_coverage") >= register_coverage_threshold) &
                (col("cashier_exclusivity") >= cashier_exclusivity_threshold) &
                (col("cashier_account_appearances") >= min_appearances) &
                (col("suspicion_score") >= min_suspicion_score)
            ).orderBy(col("suspicion_score").desc())
            
            logger.info(f"Found {suspicious_cases.count()} suspicious cases")
            return suspicious_cases
            
        except Exception as e:
            logger.error(f"Error identifying suspicious cases: {str(e)}")
            raise
    
    def compute_custom_suspicion_score(self, suspicious_df: pd.DataFrame,
                                     alpha: float = 0.6, 
                                     beta: float = 0.4) -> pd.DataFrame:
        """
        Compute custom suspicion scores based on point ratio deviation and cashier risk
        
        Args:
            suspicious_df: Input DataFrame with suspicious cases
            alpha: Weight for point ratio deviation
            beta: Weight for cashier risk
            
        Returns:
            DataFrame with custom suspicion scores
        """
        try:
            df = suspicious_df.copy()
            
            # Calculate expected points (assuming 1 point per 20 currency units)
            df['expected_points'] = df['sum_amount'] / 20.0
            
            # Calculate point ratio deviation
            df['point_ratio_deviation'] = abs(
                (df['sum_points'] / (df['expected_points'] + 1e-6)) - 1
            )
            
            # Calculate cashier risk
            df['n_unique_cashiers'] = df['unique_cashiers'].apply(
                lambda x: len(x) if isinstance(x, (list, set)) else 1
            )
            df['cashier_risk'] = 1.0 / df['n_unique_cashiers'].replace(0, 1)
            
            # Compute custom suspicion score
            df['suspicion_score'] = (
                alpha * df['point_ratio_deviation'] + 
                beta * df['cashier_risk']
            ).clip(upper=1.0).round(3)
            
            result_columns = [
                'client_id', 'sum_amount', 'sum_points', 
                'n_unique_cashiers', 'suspicion_score'
            ]
            
            logger.info("Custom suspicion scores computed successfully")
            return df[result_columns]
            
        except Exception as e:
            logger.error(f"Error computing custom suspicion scores: {str(e)}")
            raise
    
    def run_scenario_analysis(self, scenario_result_df: pd.DataFrame,
                            alpha: float = 0.6, 
                            beta: float = 0.4) -> pd.DataFrame:
        """
        Run scenario-based analysis with custom scoring
        
        Args:
            scenario_result_df: Results from scenario detection
            alpha: Weight for point ratio deviation
            beta: Weight for cashier risk
            
        Returns:
            DataFrame with scenario analysis results
        """
        try:
            score_df = self.compute_custom_suspicion_score(
                scenario_result_df, alpha, beta
            )
            
            result = score_df.sort_values(
                by='suspicion_score', ascending=False
            ).reset_index(drop=True)
            
            logger.info("Scenario analysis completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Error in scenario analysis: {str(e)}")
            raise

# COMMAND ----------

# MAGIC %md
# MAGIC # modeling and  pipeline 

# COMMAND ----------

from datetime import datetime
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

# MAGIC %md
# MAGIC # resultats 

# COMMAND ----------

dataset_path_recipt = data
weekly_config = FraudDetectionConfig()
workflow = FraudDetectionWorkflow(dataset_path_recipt, weekly_config)
results = workflow.run_complete_analysis()

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from data_science_dev.fraud_detection_fid.account_cashier_suspicious_list_2025_11_11_09_42

# COMMAND ----------

# MAGIC %sql
# MAGIC select client_id , cashier_id ,suspicion_score from data_science_dev.fraud_detection_fid.account_cashier_suspicious_list_2025_11_11_09_42 limit 100

# COMMAND ----------

# MAGIC %md
# MAGIC ### Machine  learning   : 
# MAGIC  

# COMMAND ----------

# MAGIC %md
# MAGIC as  perspective  ,  I will work  on this priject  and  ameliorte  it  in  next  months using  machine  learning algorithms   ( in the same thing ,  we  have  already tracked  some labeling data  )