from fastapi import APIRouter, UploadFile, Form, Request, HTTPException
from azure.core.exceptions import HttpResponseError
from app.services.serializer import serialize_result
import asyncio

router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/bmp",
}

VALID_USE_CASES = {"invoice", "receipt", "identity"}
VALID_PROVIDERS = {"documentintelligence", "openai"}


@router.post("/analyze")
async def analyze_document(
    request: Request,
    use_case: str = Form(...),
    provider: str = Form(default="documentintelligence"),
    file: UploadFile = Form(...),
):
    # Validate use_case
    if use_case not in VALID_USE_CASES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid use_case: '{use_case}'. Must be one of: invoice, receipt, identity",
        )

    # Validate provider
    if provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid provider: '{provider}'. Must be one of: documentintelligence, openai",
        )

    # Validate file type
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: '{file.content_type}'. Accepted: PDF, JPEG, PNG, TIFF, BMP",
        )

    # Read file bytes
    file_bytes = await file.read()

    # Dispatch to correct client
    if provider == "documentintelligence":
        azure_client = request.app.state.azure_client
        try:
            result = await asyncio.wait_for(
                azure_client.analyze(use_case, file_bytes),
                timeout=120.0,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except asyncio.TimeoutError as e:
            raise HTTPException(
                status_code=504,
                detail="Azure Document Intelligence request timed out",
            ) from e
        except HttpResponseError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Azure Document Intelligence error: {e.message}",
            ) from e

        return {
            **serialize_result(use_case, result),
            "provider": "documentintelligence",
        }

    elif provider == "openai":
        openai_client = request.app.state.openai_client
        if openai_client is None:
            raise HTTPException(
                status_code=503,
                detail="Azure OpenAI client not configured. Set AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_MODEL_NAME environment variables.",
            )

        try:
            result = await asyncio.wait_for(
                openai_client.analyze(use_case, file_bytes),
                timeout=120.0,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except asyncio.TimeoutError as e:
            raise HTTPException(
                status_code=504,
                detail="Azure OpenAI request timed out",
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=502, detail=f"Azure OpenAI error: {str(e)}"
            ) from e

        # OpenAI returns already-normalized result: {doc_type, fields}
        return {
            "use_case": use_case,
            "provider": "openai",
            "documents": [result],
        }
