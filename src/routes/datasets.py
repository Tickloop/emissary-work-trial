from fastapi import APIRouter

router = APIRouter()

@router.get("/")
def list_datasets():
    """List all datasets."""
    return {"message": "List of datasets"}