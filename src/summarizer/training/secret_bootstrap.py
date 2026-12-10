"""Load approved integration credentials before the training process imports SDKs."""
import json
import os
import sys

import boto3

ALLOWED_KEYS = ("HF_TOKEN", "WANDB_API_KEY", "LOGFIRE_TOKEN")


def load_secret(secret_id: str) -> None:
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
    response = boto3.client("secretsmanager", region_name=region).get_secret_value(SecretId=secret_id)
    secret = json.loads(response["SecretString"])
    if not isinstance(secret, dict):
        raise ValueError("Integration secret must be a JSON object")
    for key in ALLOWED_KEYS:
        value = secret.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Invalid value for {key}")
        if value:
            os.environ[key] = value


def main():
    if len(sys.argv) < 2 or not os.getenv("UDS_SECRET_ARN"):
        raise SystemExit("Training command and UDS_SECRET_ARN are required")
    load_secret(os.environ["UDS_SECRET_ARN"])
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
