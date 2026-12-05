"""Helpers that build small PDFs in memory, so tests need no sample files and no extra packages."""

from __future__ import annotations

import io

from pypdf import PdfWriter


def make_text_pdf(pages: list[str]) -> bytes:
    """Build a minimal PDF whose pages contain the given text (one string per page).

    Args:
        pages: The text for each page. Use only plain ASCII without ``(``, ``)`` or ``\\``.

    Returns:
        The bytes of a valid PDF that pypdf can extract text from.
    """
    objects: list[bytes] = []
    n = len(pages)
    # Object numbers: 1 catalog, 2 page tree, 3 font, then (page, content) pairs.
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content_no = 5 + 2 * i
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_no} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    out += (trailer + f"startxref\n{xref_at}\n%%EOF\n").encode()
    return bytes(out)


def make_blank_pdf(page_count: int = 1) -> bytes:
    """Build a PDF with empty pages, which behaves like a scanned document (no text layer).

    Args:
        page_count: Number of blank pages.

    Returns:
        The bytes of the PDF.
    """
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_encrypted_pdf(password: str = "secret") -> bytes:
    """Build a password-protected PDF.

    Args:
        password: The password required to open it.

    Returns:
        The bytes of the encrypted PDF.
    """
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt(password, algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()
