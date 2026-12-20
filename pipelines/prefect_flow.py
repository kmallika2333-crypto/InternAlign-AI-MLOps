from prefect import flow, task
from pipelines.validate_data import main as validate
from pipelines.train import main as train

@task(name="Validate-training-data")
def validate_task():
    validate()

@task(name="Train-and-track-model")
def train_task():
    train()

@flow(name="InternAlign-MLOps-Pipeline")
def internalign_pipeline():
    validate_task()
    train_task()

if __name__ == "__main__":
    internalign_pipeline()
