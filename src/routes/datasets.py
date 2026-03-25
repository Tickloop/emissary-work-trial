import io
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from src.core.db import dep_session
from src.core.s3 import download_file, upload_file
from src.repositories import datasets_repository
from src.schemas import DatasetCategory, DatasetResponse

router = APIRouter()


@router.get("/", response_model=list[DatasetResponse])
async def list_datasets(session: dep_session) -> list[DatasetResponse]:
    datasets = await datasets_repository.get_all(session)
    return [DatasetResponse.model_validate(d) for d in datasets]


@router.post("/", response_model=DatasetResponse, status_code=201)
async def create_dataset(
    session: dep_session,
    name: str = Form(...),
    category: DatasetCategory = Form(...),
    file: UploadFile = File(...),
) -> DatasetResponse:
    """ Create a new dataset.
        The dataset file is uploaded to S3 and its metadata is stored in the database.
        We do not check for duplicate files or names
    """
    dataset_id = uuid.uuid4()
    key = f"{category.value}/{dataset_id}/{file.filename}"

    content = await file.read()

    upload_file(
        key,
        io.BytesIO(content),
        len(content),
        file.content_type or "application/octet-stream",
    )

    dataset = await datasets_repository.create(
        session,
        {
            "id": dataset_id,
            "name": name,
            "category": category.value,
            "loc": key,
        },
    )
    return DatasetResponse.model_validate(dataset)


@router.get("/{id}", response_model=DatasetResponse)
async def get_dataset(id: uuid.UUID, session: dep_session) -> DatasetResponse:
    dataset = await datasets_repository.get(session, id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return DatasetResponse.model_validate(dataset)


@router.get("/{id}/download")
async def download_dataset(id: uuid.UUID, session: dep_session) -> StreamingResponse:
    dataset = await datasets_repository.get(session, id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")

    data, _, content_type = download_file(dataset.loc)
    filename = dataset.loc.rsplit("/", 1)[-1]

    return StreamingResponse(
        data,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
