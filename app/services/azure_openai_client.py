"""Azure OpenAI GPT-4o-mini vision client for document extraction."""

import base64
import json
import os

from openai import AsyncOpenAI

from app.services.pdf_converter import pdf_to_images
from app.services.prompt_templates import PROMPTS_BY_USE_CASE


class AzureOpenAIClient:
    """Azure OpenAI gpt-4o-mini vision client for document extraction."""

    def __init__(self):
        self._endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        self._api_key = os.environ.get("AZURE_OPENAI_API_KEY")
        self._model_name = os.environ.get("AZURE_OPENAI_MODEL_NAME")

        if not all([self._endpoint, self._api_key, self._model_name]):
            missing = [
                name
                for name, val in [
                    ("AZURE_OPENAI_ENDPOINT", self._endpoint),
                    ("AZURE_OPENAI_API_KEY", self._api_key),
                    ("AZURE_OPENAI_MODEL_NAME", self._model_name),
                ]
                if not val
            ]
            raise ValueError(
                f"Missing Azure OpenAI configuration: {', '.join(missing)}"
            )

        self._client: AsyncOpenAI | None = None

    async def initialize(self):
        """Initialize the async OpenAI client pointing to Azure base URL."""
        self._client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._endpoint,
        )

    async def close(self):
        """Close the client."""
        if self._client:
            await self._client.close()

    async def analyze(self, use_case: str, file_bytes: bytes) -> dict:
        """
        Analyze a document using gpt-4o-mini vision with structured output.

        Args:
            use_case: "invoice", "receipt", or "identity"
            file_bytes: Document file content (PDF, JPEG, PNG, etc.)

        Returns:
            Dictionary with structure: {doc_type, fields}
            where fields: {field_name: {value: <extracted>, confidence: null}}
        """
        if use_case not in PROMPTS_BY_USE_CASE:
            raise ValueError(f"Invalid use_case: {use_case}")

        # Determine content type from magic bytes
        content_type = self._detect_content_type(file_bytes)

        # Convert PDF to images if needed
        if content_type == "application/pdf":
            images = pdf_to_images(file_bytes)
        else:
            images = [file_bytes]

        # Process first page/image only (for simplicity; can extend for multi-page)
        image_bytes = images[0]
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        # Infer image media type
        image_media_type = self._infer_image_media_type(content_type, image_bytes)

        # Build input for the Responses API
        prompts = PROMPTS_BY_USE_CASE[use_case]
        input_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"{prompts['system']}\n\n{prompts['user']}",
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:{image_media_type};base64,{image_base64}",
                    },
                ],
            }
        ]

        # Call Azure OpenAI Responses API with structured JSON output
        response = await self._client.responses.create(
            model=self._model_name,
            input=input_messages,
            text={
                "format": {
                    "type": "json_schema",
                    "name": f"{use_case}_extraction",
                    "schema": prompts.get("schema"),
                    "strict": False,
                }
            },
        )

        # Parse JSON from the response output text
        response_text = response.output_text
        extracted_data = json.loads(response_text)

        # Normalize to DI format
        return self._normalize_response(use_case, extracted_data)

    def _detect_content_type(self, file_bytes: bytes) -> str:
        """Detect content type from file magic bytes."""
        if file_bytes.startswith(b"%PDF"):
            return "application/pdf"
        if file_bytes.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if file_bytes.startswith(b"\x89PNG"):
            return "image/png"
        if file_bytes.startswith(b"II\x2a\x00") or file_bytes.startswith(b"MM\x00\x2a"):
            return "image/tiff"
        return "image/jpeg"  # Default

    def _infer_image_media_type(self, original_type: str, image_bytes: bytes) -> str:
        """Infer media type of the image (after potential conversion)."""
        if original_type == "application/pdf":
            return "image/jpeg"  # pdf_to_images returns JPEG
        if original_type.startswith("image/"):
            return original_type
        return "image/jpeg"

    def _normalize_response(self, use_case: str, extracted_data: dict) -> dict:
        """
        Normalize OpenAI response to DI format.

        Returns: {doc_type, fields}
        where fields: {field_name: {value: <any>, confidence: null}}
        """
        doc_type_map = {
            "invoice": "prebuilt-invoice",
            "receipt": "prebuilt-receipt",
            "identity": "prebuilt-identity",
        }

        fields = {}
        for field_name, value in extracted_data.items():
            fields[field_name] = {
                "value": value,
                "confidence": None,  # OpenAI doesn't provide confidence
            }

        return {
            "doc_type": doc_type_map[use_case],
            "fields": fields,
        }
