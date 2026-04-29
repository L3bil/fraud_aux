from datetime import datetime


def execution_timestamp() -> str:
    return datetime.now().strftime("%Y_%m_%d_%H_%M")
