"""PDF to image conversion using PyMuPDF (fitz)."""

import fitz


def pdf_to_images(pdf_bytes: bytes) -> list[bytes]:
    """
    Convert PDF pages to JPEG images.

    Args:
        pdf_bytes: PDF file content

    Returns:
        List of JPEG bytes, one per page. For single-page documents (invoice, receipt),
        len(result) == 1. For multi-page (identity with front+back), len(result) >= 2.

    Raises:
        ValueError: if PDF is corrupted or unreadable
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        images = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            # Render at 200 DPI (standard for document scanning)
            pix = page.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72), alpha=False)
            # Save as JPEG bytes
            jpeg_bytes = pix.tobytes(output="jpeg", jpg_quality=90)
            images.append(jpeg_bytes)
        doc.close()
        return images
    except Exception as e:
        raise ValueError(f"Failed to convert PDF: {str(e)}") from e
