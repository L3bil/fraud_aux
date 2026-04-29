from src.config import FraudDetectionConfig
from src.data.data_loader import FraudDataLoader
from src.pipelines.pipeline import FraudDetectionWorkflow


def main():
    # In Databricks, `spark` is available as a global SparkSession.
    config = FraudDetectionConfig()
    data = FraudDataLoader(spark, config).load()  # noqa: F821
    results = FraudDetectionWorkflow(data, config).run_complete_analysis()
    print("Saved tables:", results.get("saved_tables", {}))


if __name__ == "__main__":
    main()
