"""Test the PDF converter module — pdf_to_images function."""

import pytest
from unittest.mock import patch, MagicMock


class TestPdfToImages:
    """RED: pdf_to_images behavior from spec"""

    def test_valid_pdf_bytes_returns_list_of_jpeg_bytes(self):
        """GREEN: valid PDF bytes → returns list of JPEG bytes (one per page)"""
        # Arrange: mock fitz to return a single-page PDF
        mock_page = MagicMock()
        mock_pix = MagicMock()
        mock_pix.tobytes.return_value = b"\xff\xd8\xff\xe0real-jpeg-data"
        mock_page.get_pixmap.return_value = mock_pix

        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 1
        mock_doc.__getitem__.side_effect = lambda i: mock_page

        with patch("app.services.pdf_converter.fitz") as mock_fitz:
            mock_fitz.open.return_value = mock_doc
            mock_fitz.Matrix.return_value = MagicMock()

            from app.services.pdf_converter import pdf_to_images

            result = pdf_to_images(b"any-pdf-bytes")

        # Assert
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0] == b"\xff\xd8\xff\xe0real-jpeg-data"

    def test_non_pdf_bytes_raises_value_error(self):
        """GREEN: non-PDF bytes → raises ValueError"""
        non_pdf = b"This is not a PDF file"
        from app.services.pdf_converter import pdf_to_images

        with pytest.raises(ValueError) as exc_info:
            pdf_to_images(non_pdf)

        assert "Failed to convert PDF" in str(exc_info.value)

    def test_empty_pdf_returns_empty_list(self):
        """GREEN: empty PDF → returns empty list (no pages)"""
        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 0

        with patch("app.services.pdf_converter.fitz") as mock_fitz:
            mock_fitz.open.return_value = mock_doc
            mock_fitz.Matrix.return_value = MagicMock()

            from app.services.pdf_converter import pdf_to_images

            result = pdf_to_images(b"empty-pdf")

        assert result == []

    def test_multipage_pdf_returns_multiple_images(self):
        """GREEN: multi-page PDF → returns one JPEG per page"""
        # We can't easily create a real multipage PDF in memory,
        # so we mock fitz.open to return a doc with 3 pages
        mock_page = MagicMock()
        mock_pix = MagicMock()
        mock_pix.tobytes.return_value = b"\xff\xd8\xff\xe0fake-jpeg-data"
        mock_page.get_pixmap.return_value = mock_pix

        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 3
        mock_doc.__getitem__.side_effect = lambda i: mock_page

        with patch("app.services.pdf_converter.fitz") as mock_fitz:
            mock_fitz.open.return_value = mock_doc
            mock_fitz.Matrix.return_value = MagicMock()

            from app.services.pdf_converter import pdf_to_images

            result = pdf_to_images(b"fake-pdf")

        assert len(result) == 3
        assert all(isinstance(img, bytes) for img in result)

    def test_corrupted_pdf_raises_value_error(self):
        """GREEN: corrupted PDF that fitz can't open → ValueError"""
        from app.services.pdf_converter import pdf_to_images

        with patch("app.services.pdf_converter.fitz") as mock_fitz:
            mock_fitz.open.side_effect = Exception("Corrupted PDF")

            with pytest.raises(ValueError) as exc_info:
                pdf_to_images(b"corrupted-pdf")

            assert "Failed to convert PDF" in str(exc_info.value)
            assert "Corrupted PDF" in str(exc_info.value)
