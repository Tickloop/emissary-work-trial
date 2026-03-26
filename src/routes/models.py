from fastapi import APIRouter

from src.schemas.models import ModelResponse

router = APIRouter()

MODELS: list[dict] = [
    {"id": "qwen-2.5-7b", "name": "Qwen 2.5 7B", "family": "qwen", "size": "7B"},
    {"id": "qwen-2.5-14b", "name": "Qwen 2.5 14B", "family": "qwen", "size": "14B"},
    {"id": "qwen-2.5-72b", "name": "Qwen 2.5 72B", "family": "qwen", "size": "72B"},
    {"id": "llama-3.1-8b", "name": "LLaMA 3.1 8B", "family": "llama", "size": "8B"},
    {"id": "llama-3.1-70b", "name": "LLaMA 3.1 70B", "family": "llama", "size": "70B"},
    {"id": "phi-4-mini", "name": "Phi-4 Mini", "family": "phi", "size": "3.8B"},
    {"id": "phi-4", "name": "Phi-4", "family": "phi", "size": "14B"},
    {"id": "olmo-2-7b", "name": "OLMo 2 7B", "family": "olmo", "size": "7B"},
    {"id": "olmo-2-13b", "name": "OLMo 2 13B", "family": "olmo", "size": "13B"},
    {
        "id": "deepseek-r1-7b",
        "name": "DeepSeek R1 7B",
        "family": "deepseek",
        "size": "7B",
    },
    {
        "id": "deepseek-r1-70b",
        "name": "DeepSeek R1 70B",
        "family": "deepseek",
        "size": "70B",
    },
]

# used in create_training_run to check if model is supported
MODEL_IDS: set[str] = {m["id"] for m in MODELS}

@router.get("/", response_model=list[ModelResponse])
def list_models() -> list[ModelResponse]:
    return [ModelResponse(**m) for m in MODELS]
