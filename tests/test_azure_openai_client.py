"""Test the Azure OpenAI client — AzureOpenAIClient class."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


def make_mock_response(json_text: str):
    """Build a mock Responses API response with output_text."""
    mock_response = MagicMock()
    mock_response.output_text = json_text
    return mock_response


def make_mock_client(json_text: str):
    """Build a mock AsyncOpenAI client whose responses.create returns a response."""
    mock_client = AsyncMock()
    mock_client.responses.create = AsyncMock(return_value=make_mock_response(json_text))
    return mock_client


class TestAzureOpenAIClientInit:
    """RED: AzureOpenAIClient initialization from spec"""

    def test_init_missing_env_vars_raises_value_error(self):
        """GREEN: missing AZURE_OPENAI_* env vars → ValueError"""
        with patch.dict("os.environ", {}, clear=True):
            from app.services.azure_openai_client import AzureOpenAIClient

            with pytest.raises(ValueError) as exc_info:
                AzureOpenAIClient()

            assert "AZURE_OPENAI" in str(exc_info.value)

    def test_init_missing_endpoint_raises_value_error(self):
        """GREEN: missing AZURE_OPENAI_ENDPOINT → ValueError"""
        with patch.dict(
            "os.environ",
            {"AZURE_OPENAI_API_KEY": "key", "AZURE_OPENAI_MODEL_NAME": "model"},
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            with pytest.raises(ValueError) as exc_info:
                AzureOpenAIClient()

            assert "AZURE_OPENAI_ENDPOINT" in str(exc_info.value)

    def test_init_missing_api_key_raises_value_error(self):
        """GREEN: missing AZURE_OPENAI_API_KEY → ValueError"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_MODEL_NAME": "model",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            with pytest.raises(ValueError) as exc_info:
                AzureOpenAIClient()

            assert "AZURE_OPENAI_API_KEY" in str(exc_info.value)

    def test_init_missing_model_name_raises_value_error(self):
        """GREEN: missing AZURE_OPENAI_MODEL_NAME → ValueError"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "key",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            with pytest.raises(ValueError) as exc_info:
                AzureOpenAIClient()

            assert "AZURE_OPENAI_MODEL_NAME" in str(exc_info.value)


class TestAzureOpenAIClientAnalyze:
    """RED: AzureOpenAIClient.analyze() behavior from spec"""

    @pytest.mark.asyncio
    async def test_analyze_invalid_use_case_raises_value_error(self):
        """GREEN: invalid use_case → ValueError"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            await client.initialize()

            with pytest.raises(ValueError) as exc_info:
                await client.analyze("invalid_use_case", b"fake bytes")

            assert "Invalid use_case" in str(exc_info.value)
            await client.close()

    @pytest.mark.asyncio
    async def test_analyze_valid_invoice_returns_di_format(self):
        """GREEN: valid invoice → returns DI-compatible format {doc_type, fields}"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            client._client = make_mock_client(
                '{"VendorName": "Acme Corp", "InvoiceTotal": 199.99}'
            )
            result = await client.analyze("invoice", b"fake image bytes")
            await client.close()

        assert result["doc_type"] == "prebuilt-invoice"
        assert "fields" in result
        assert result["fields"]["VendorName"]["value"] == "Acme Corp"
        assert result["fields"]["InvoiceTotal"]["value"] == 199.99
        assert result["fields"]["VendorName"]["confidence"] is None
        assert result["fields"]["InvoiceTotal"]["confidence"] is None

    @pytest.mark.asyncio
    async def test_analyze_valid_receipt_returns_di_format(self):
        """GREEN: valid receipt → doc_type is prebuilt-receipt"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            client._client = make_mock_client(
                '{"MerchantName": "Starbucks", "Total": 12.50}'
            )
            result = await client.analyze("receipt", b"fake image bytes")
            await client.close()

        assert result["doc_type"] == "prebuilt-receipt"
        assert result["fields"]["MerchantName"]["value"] == "Starbucks"
        assert result["fields"]["Total"]["value"] == 12.50

    @pytest.mark.asyncio
    async def test_analyze_valid_identity_returns_di_format(self):
        """GREEN: valid identity → doc_type is prebuilt-identity"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            client._client = make_mock_client(
                '{"FirstName": "John", "LastName": "Doe"}'
            )
            result = await client.analyze("identity", b"fake image bytes")
            await client.close()

        assert result["doc_type"] == "prebuilt-identity"
        assert result["fields"]["FirstName"]["value"] == "John"
        assert result["fields"]["LastName"]["value"] == "Doe"

    @pytest.mark.asyncio
    async def test_analyze_pdf_converts_to_images_first(self):
        """GREEN: PDF bytes → pdf_to_images called, JPEG sent to OpenAI"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            with patch(
                "app.services.azure_openai_client.pdf_to_images"
            ) as mock_convert:
                mock_convert.return_value = [b"fake-jpeg-bytes"]

                client = AzureOpenAIClient()
                client._client = make_mock_client('{"VendorName": "Test"}')
                await client.analyze("invoice", b"%PDF-fake-bytes")
                await client.close()

            mock_convert.assert_called_once_with(b"%PDF-fake-bytes")

    @pytest.mark.asyncio
    async def test_analyze_jpeg_passes_through_directly(self):
        """GREEN: JPEG bytes → pdf_to_images NOT called"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            with patch(
                "app.services.azure_openai_client.pdf_to_images"
            ) as mock_convert:
                client = AzureOpenAIClient()
                client._client = make_mock_client('{"VendorName": "Test"}')
                await client.analyze("invoice", b"\xff\xd8\xff\xe0fake-jpeg")
                await client.close()

            mock_convert.assert_not_called()

    @pytest.mark.asyncio
    async def test_analyze_calls_responses_api_with_correct_structure(self):
        """GREEN: API call uses responses.create with input_text + input_image + json_schema"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            mock_client = make_mock_client('{"VendorName": "Test"}')
            client = AzureOpenAIClient()
            client._client = mock_client
            await client.analyze("invoice", b"\xff\xd8\xfftest")
            await client.close()

            call_kwargs = mock_client.responses.create.call_args.kwargs

            # Verify model and input structure
            assert call_kwargs["model"] == "gpt-4o-mini"
            input_msg = call_kwargs["input"][0]
            assert input_msg["role"] == "user"
            content = input_msg["content"]
            assert content[0]["type"] == "input_text"
            assert content[1]["type"] == "input_image"
            assert "data:image/jpeg;base64," in content[1]["image_url"]

            # Verify text format uses json_schema
            text_format = call_kwargs["text"]["format"]
            assert text_format["type"] == "json_schema"
            assert text_format["name"] == "invoice_extraction"
            assert text_format["strict"] is False

    @pytest.mark.asyncio
    async def test_analyze_malformed_json_response_raises(self):
        """GREEN: OpenAI returns non-JSON → propagates error (router catches as 502)"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            client._client = make_mock_client("This is not JSON output")

            with pytest.raises(Exception):  # json.JSONDecodeError
                await client.analyze("invoice", b"fake-bytes")

            await client.close()


class TestAzureOpenAIClientLifecycle:
    """RED: lifecycle methods"""

    @pytest.mark.asyncio
    async def test_initialize_creates_async_client(self):
        """GREEN: initialize() creates AsyncOpenAI instance with base_url"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            await client.initialize()

            assert client._client is not None
            await client.close()

    @pytest.mark.asyncio
    async def test_close_without_init_is_safe(self):
        """GREEN: close() is safe even if not initialized"""
        with patch.dict(
            "os.environ",
            {
                "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/openai/v1",
                "AZURE_OPENAI_API_KEY": "test-key",
                "AZURE_OPENAI_MODEL_NAME": "gpt-4o-mini",
            },
            clear=True,
        ):
            from app.services.azure_openai_client import AzureOpenAIClient

            client = AzureOpenAIClient()
            await client.close()  # Should not raise
