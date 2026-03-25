from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.routes import datasets_router, gpu_instances_router, models_router, training_runs_router, webhooks_router
import uvicorn

app = FastAPI(
    title="Model Fine Tuning API",
    description="Manage model fine-tuning job lifecycle",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MARK: Routers
app.include_router(datasets_router, prefix="/api/v1/datasets", tags=["datasets"])
app.include_router(models_router, prefix="/api/v1/models", tags=["models"])
app.include_router(training_runs_router, prefix="/api/v1/training-runs", tags=["training-runs"])
app.include_router(gpu_instances_router, prefix="/api/v1/gpu-instances", tags=["gpu-instances"])
app.include_router(webhooks_router, prefix="/webhooks/v1", tags=["webhooks"])


@app.get("/health")
def health_check():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
