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
