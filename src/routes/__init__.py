from src.routes.datasets import router as datasets_router
from src.routes.gpu_instances import router as gpu_instances_router
from src.routes.models import router as models_router
from src.routes.training_runs import router as training_runs_router
from src.routes.webhooks import router as webhooks_router

__all__ = [
    "datasets_router",
    "gpu_instances_router",
    "models_router",
    "training_runs_router",
    "webhooks_router",
]
