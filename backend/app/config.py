import os
import boto3
from dotenv import load_dotenv

load_dotenv()

def load_settings() -> dict:
    cfg = {
        # Database Settings
        "DB_HOST": os.getenv("DB_HOST"),
        "DB_PORT": os.getenv("DB_PORT", "5432"),
        "DB_USER": os.getenv("DB_USER"),
        "DB_PASSWORD": os.getenv("DB_PASSWORD"),
        "DB_NAME": os.getenv("DB_NAME", "hospital_db"),
        "DB_SSL": os.getenv("DB_SSL", "false"),

        # Service & Provider
        "APP_VERSION": os.getenv("APP_VERSION", "v3.0-PROD-GUARDED"),
        "AI_PROVIDER": os.getenv("AI_PROVIDER", "local"),       # 'local' (Ollama) or 'aws' (Bedrock)
        "DATASET_SOURCE": os.getenv("DATASET_SOURCE", "local"), # 'local' or 's3'
        "S3_BUCKET": os.getenv("S3_BUCKET", ""),
        "S3_DATASET_KEY": os.getenv("S3_DATASET_KEY", "medical_dataset.json"),
        "AWS_REGION": os.getenv("AWS_REGION", "ap-south-1"),

        # Models
        "OLLAMA_URL": os.getenv("OLLAMA_URL", "http://10.0.1.7:11434"),
        "OLLAMA_TEXT_MODEL": os.getenv("OLLAMA_TEXT_MODEL", "llama3.2:3b"),
        "OLLAMA_VISION_MODEL": os.getenv("OLLAMA_VISION_MODEL", "moondream"),
        "OLLAMA_EMBED_MODEL": os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        "BEDROCK_MODEL_ID": os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
        "BEDROCK_EMBED_MODEL_ID": os.getenv("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),

        # Production RAG Hyperparameters
        "CHUNK_SIZE": int(os.getenv("CHUNK_SIZE", "300")),
        "CHUNK_OVERLAP": int(os.getenv("CHUNK_OVERLAP", "50")),
        "TOP_K": int(os.getenv("TOP_K", "6")),
        "RERANK_TOP_N": int(os.getenv("RERANK_TOP_N", "2")),
        "SIMILARITY_THRESHOLD": float(os.getenv("SIMILARITY_THRESHOLD", "0.35")),
        "TEMPERATURE": float(os.getenv("TEMPERATURE", "0.1")),
        "MAX_TOKENS": int(os.getenv("MAX_TOKENS", "600")),

       #MLFlow
       "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://localhost:6001"),
       "API_CHAT_URL": os.getenv("API_CHAT_URL", "http://localhost:8000/api/chat"),
    }

    if not cfg["DB_HOST"]:
        prefix = os.getenv("SSM_PREFIX", "/healthcare/prod")
        try:
            ssm = boto3.client("ssm", region_name=cfg["AWS_REGION"])
            keys = [
                "DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD", "DB_NAME",
                "DB_SSL", "AI_PROVIDER", "DATASET_SOURCE", "S3_BUCKET", "BEDROCK_MODEL_ID"
            ]
            resp = ssm.get_parameters(Names=[f"{prefix}/{k}" for k in keys], WithDecryption=True)
            for p in resp.get("Parameters", []):
                k = p["Name"].split("/")[-1]
                if not cfg.get(k):
                    cfg[k] = p["Value"]
            print("Loaded configuration from AWS SSM Parameter Store.")
        except Exception as e:
            print(f"SSM lookup skipped (Local Mode): {e}")

    return cfg

SETTINGS = load_settings()
