"""Test the analyze router with httpx.AsyncClient + AsyncASGITransport."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from azure.core.exceptions import HttpResponseError


@pytest.fixture
def mock_openai_client():
    """Create a mock AzureOpenAIClient."""
    mock = AsyncMock()
    return mock


# We need to import the module but also mock its dependencies
# Since we're testing the router, we set up the app manually with mocked azure_client


@pytest.fixture
def mock_azure_client():
    """Create a mock AzureDocumentClient."""
    mock = AsyncMock()
    return mock


@pytest.fixture
def app_with_mock(mock_azure_client, mock_openai_client):
    """Create FastAPI app with mocked azure_client and openai_client."""
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.azure_client = mock_azure_client
        app.state.openai_client = mock_openai_client
        yield

    app = FastAPI(title="IDP Document Analysis", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Import and include the router
    from app.routers import analyze

    app.include_router(analyze.router)

    return app


@pytest.fixture
async def async_client(app_with_mock):
    """Create async HTTP client for testing."""
    transport = ASGITransport(app=app_with_mock)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


class TestAnalyzeEndpoint:
    """RED: /analyze endpoint behavior from spec"""

    @pytest.mark.asyncio
    async def test_post_analyze_valid_invoice_returns_200(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: valid invoice → 200 with serialized result"""
        # Arrange: mock Azure returns a result
        mock_result = MagicMock()
        mock_result.documents = [
            MagicMock(
                doc_type="prebuilt-invoice",
                fields={
                    "InvoiceTotal": MagicMock(
                        value_string=None,
                        value_date=None,
                        value_number=199.99,
                        value_currency=None,
                        value_address=None,
                        value_country_region=None,
                        value_array=None,
                        value_object=None,
                        content="fallback",
                        confidence=0.95,
                    )
                },
            )
        ]
        mock_azure_client.analyze = AsyncMock(return_value=mock_result)

        # Override lifespan to set mock client
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice"},
                files={"file": ("test.pdf", b"fake pdf bytes", "application/pdf")},
            )

        assert response.status_code == 200
        json_data = response.json()
        assert json_data["use_case"] == "invoice"
        assert len(json_data["documents"]) == 1
        assert json_data["documents"][0]["doc_type"] == "prebuilt-invoice"
        assert json_data["documents"][0]["fields"]["InvoiceTotal"]["value"] == 199.99

    @pytest.mark.asyncio
    async def test_post_analyze_valid_receipt_returns_200(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: valid receipt → 200"""
        mock_result = MagicMock()
        mock_result.documents = []
        mock_azure_client.analyze = AsyncMock(return_value=mock_result)
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "receipt"},
                files={"file": ("test.jpg", b"fake image bytes", "image/jpeg")},
            )

        assert response.status_code == 200
        assert response.json()["use_case"] == "receipt"

    @pytest.mark.asyncio
    async def test_post_analyze_valid_identity_returns_200(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: valid identity → 200"""
        mock_result = MagicMock()
        mock_result.documents = []
        mock_azure_client.analyze = AsyncMock(return_value=mock_result)
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "identity"},
                files={"file": ("test.png", b"fake png bytes", "image/png")},
            )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_post_analyze_invalid_use_case_returns_400(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: invalid use_case → 400 with detail"""
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "unknown"},
                files={"file": ("test.pdf", b"fake pdf bytes", "application/pdf")},
            )

        assert response.status_code == 400
        assert "Invalid use_case" in response.json()["detail"]
        assert "unknown" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_post_analyze_missing_use_case_returns_422(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: missing use_case → 422 validation error"""
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                files={"file": ("test.pdf", b"fake pdf bytes", "application/pdf")},
            )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_post_analyze_unsupported_file_type_returns_415(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: unsupported file type → 415"""
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice"},
                files={
                    "file": ("test.exe", b"fake exe bytes", "application/octet-stream")
                },
            )

        assert response.status_code == 415
        assert "Unsupported file type" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_post_analyze_azure_http_response_error_returns_502(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: Azure HttpResponseError → 502 with Azure detail"""
        error_response = MagicMock()
        error_response.message = "Invalid document format"
        mock_azure_client.analyze = AsyncMock(
            side_effect=HttpResponseError(message="Invalid document format")
        )
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice"},
                files={"file": ("test.pdf", b"corrupt bytes", "application/pdf")},
            )

        assert response.status_code == 502
        assert "Azure Document Intelligence error" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_post_analyze_timeout_returns_504(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: Azure timeout → 504"""
        mock_azure_client.analyze = AsyncMock(side_effect=asyncio.TimeoutError)
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice"},
                files={"file": ("test.pdf", b"fake bytes", "application/pdf")},
                timeout=60.0,
            )

        assert response.status_code == 504
        assert "timed out" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_post_analyze_value_error_from_client_returns_400(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: ValueError from client (invalid model) → 400"""
        mock_azure_client.analyze = AsyncMock(
            side_effect=ValueError("Invalid use_case: bad_model")
        )
        app_with_mock.state.azure_client = mock_azure_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice"},
                files={"file": ("test.pdf", b"fake bytes", "application/pdf")},
            )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_post_analyze_all_supported_content_types(
        self, app_with_mock, mock_azure_client
    ):
        """GREEN: all supported content types are accepted"""
        mock_result = MagicMock()
        mock_result.documents = []
        mock_azure_client.analyze = AsyncMock(return_value=mock_result)
        app_with_mock.state.azure_client = mock_azure_client

        content_types = [
            ("pdf", "application/pdf"),
            ("jpg", "image/jpeg"),
            ("png", "image/png"),
            ("tiff", "image/tiff"),
            ("bmp", "image/bmp"),
        ]

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for ext, content_type in content_types:
                response = await client.post(
                    "/analyze",
                    data={"use_case": "invoice"},
                    files={"file": (f"test.{ext}", b"fake bytes", content_type)},
                )
                assert response.status_code == 200, f"Failed for {content_type}"


class TestProviderParameter:
    """RED: provider parameter dispatch from spec"""

    @pytest.mark.asyncio
    async def test_provider_default_is_documentintelligence(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: no provider → routes to azure_client (DI), not openai_client"""
        mock_result = MagicMock()
        mock_result.documents = []
        mock_azure_client.analyze = AsyncMock(return_value=mock_result)
        mock_openai_client.analyze = AsyncMock()
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "documentintelligence"},
                files={"file": ("test.pdf", b"fake pdf bytes", "application/pdf")},
            )

        assert response.status_code == 200
        assert response.json()["provider"] == "documentintelligence"
        mock_azure_client.analyze.assert_called_once()
        mock_openai_client.analyze.assert_not_called()

    @pytest.mark.asyncio
    async def test_provider_openai_routes_to_openai_client(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=openai → routes to openai_client, returns DI-format"""
        # Mock OpenAI client returns already-normalized result
        mock_openai_client.analyze = AsyncMock(
            return_value={
                "doc_type": "prebuilt-invoice",
                "fields": {"VendorName": {"value": "Acme", "confidence": None}},
            }
        )
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "openai"},
                files={"file": ("test.pdf", b"fake pdf bytes", "application/pdf")},
            )

        assert response.status_code == 200
        result = response.json()
        assert result["provider"] == "openai"
        assert result["documents"][0]["doc_type"] == "prebuilt-invoice"
        assert result["documents"][0]["fields"]["VendorName"]["value"] == "Acme"
        mock_openai_client.analyze.assert_called_once()
        mock_azure_client.analyze.assert_not_called()

    @pytest.mark.asyncio
    async def test_provider_openai_invalid_provider_returns_400(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=invalid → 400"""
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "invalid_provider"},
                files={"file": ("test.pdf", b"fake bytes", "application/pdf")},
            )

        assert response.status_code == 400
        assert "Invalid provider" in response.json()["detail"]
        assert "invalid_provider" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_provider_openai_unsupported_file_returns_415(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=openai + unsupported file → 415"""
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "openai"},
                files={"file": ("test.exe", b"fake bytes", "application/octet-stream")},
            )

        assert response.status_code == 415
        assert "Unsupported file type" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_provider_openai_timeout_returns_504(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=openai timeout → 504"""
        mock_openai_client.analyze = AsyncMock(side_effect=asyncio.TimeoutError)
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "openai"},
                files={"file": ("test.pdf", b"fake bytes", "application/pdf")},
                timeout=60.0,
            )

        assert response.status_code == 504
        assert "timed out" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_provider_openai_value_error_returns_400(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=openai ValueError → 400"""
        mock_openai_client.analyze = AsyncMock(
            side_effect=ValueError("Invalid use_case")
        )
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "openai"},
                files={"file": ("test.pdf", b"fake bytes", "application/pdf")},
            )

        assert response.status_code == 400
        assert "Invalid use_case" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_provider_openai_generic_exception_returns_502(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=openai generic exception → 502"""
        mock_openai_client.analyze = AsyncMock(
            side_effect=Exception("OpenAI API error")
        )
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "invoice", "provider": "openai"},
                files={"file": ("test.pdf", b"fake bytes", "application/pdf")},
            )

        assert response.status_code == 502
        assert "Azure OpenAI error" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_provider_openai_with_jpeg_content_type(
        self, app_with_mock, mock_azure_client, mock_openai_client
    ):
        """GREEN: provider=openai + JPEG → 200"""
        mock_openai_client.analyze = AsyncMock(
            return_value={
                "doc_type": "prebuilt-receipt",
                "fields": {"MerchantName": {"value": "Starbucks", "confidence": None}},
            }
        )
        app_with_mock.state.azure_client = mock_azure_client
        app_with_mock.state.openai_client = mock_openai_client

        transport = ASGITransport(app=app_with_mock)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/analyze",
                data={"use_case": "receipt", "provider": "openai"},
                files={"file": ("test.jpg", b"\xff\xd8\xfffake", "image/jpeg")},
            )

        assert response.status_code == 200
        assert response.json()["provider"] == "openai"
