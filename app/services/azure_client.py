import os
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence.aio import DocumentIntelligenceClient
from dotenv import load_dotenv

load_dotenv()

MODEL_MAP = {
    "invoice": "prebuilt-invoice",
    "receipt": "prebuilt-receipt",
    "identity": "prebuilt-idDocument",
}


class AzureDocumentClient:
    def __init__(self):
        self._endpoint = os.environ["DOCUMENTINTELLIGENCE_ENDPOINT"]
        self._key = os.environ["DOCUMENTINTELLIGENCE_API_KEY"]
        self._client: DocumentIntelligenceClient | None = None

    async def initialize(self):
        self._client = DocumentIntelligenceClient(
            endpoint=self._endpoint,
            credential=AzureKeyCredential(self._key),
        )

    async def close(self):
        if self._client:
            await self._client.close()

    async def analyze(self, use_case: str, file_bytes: bytes) -> dict:
        if use_case not in MODEL_MAP:
            raise ValueError(f"Invalid use_case: {use_case}")
        model_id = MODEL_MAP[use_case]
        poller = await self._client.begin_analyze_document(
            model_id,
            file_bytes,
            content_type="application/octet-stream",
        )
        result = await poller.result()
        return result
