"""Download the embedding and reranker models into HF_HOME (run at Docker build time so the
container never downloads at runtime and can run with HF_HUB_OFFLINE=1)."""

from huggingface_hub import snapshot_download

from core.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    for model in (settings.embedding_model, settings.reranker_model):
        path = snapshot_download(model)
        print(f"downloaded {model} -> {path}")
