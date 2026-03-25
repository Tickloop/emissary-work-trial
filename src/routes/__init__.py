from src.routes.datasets import router as datasets_router
from src.routes.models import router as models_router
from src.routes.training_runs import router as training_runs_router

__all__ = [
    "datasets_router",
    "models_router",
    "training_runs_router",
]
