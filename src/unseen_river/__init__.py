import os

# Set before huggingface_hub is imported anywhere: downloading weights sends no usage data.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
