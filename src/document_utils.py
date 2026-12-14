"""Document parsing and local asset discovery utilities for LocalLens AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def extract_text_from_upload(uploaded_file: Any) -> tuple[str, dict[str, int | str]]:
    """Extract plain text from an uploaded .txt or .pdf file.

    Args:
        uploaded_file: A Streamlit UploadedFile-like object with ``name`` and ``read``/``seek``.

    Returns:
        A tuple of ``(extracted_text, metadata)``.

    Raises:
        ValueError: If the file extension is unsupported, encrypted, or yields no text.
    """
    filename = getattr(uploaded_file, "name", "uploaded_file")
    suffix = Path(filename).suffix.lower()

    if suffix == ".txt":
        raw_bytes = uploaded_file.read()
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            raise ValueError("The uploaded .txt file is empty.")
        return text, {"filename": filename, "file_type": "TXT", "pages": 1, "characters": len(text)}

    if suffix == ".pdf":
        uploaded_file.seek(0)
        try:
            reader = PdfReader(uploaded_file)
        except Exception as exc:  # pragma: no cover - defensive guard for malformed PDFs
            raise ValueError(f"Unable to read PDF '{filename}': {exc}") from exc

        if reader.is_encrypted:
            raise ValueError(
                f"'{filename}' is password-protected. Please upload an unencrypted PDF or paste the circular text."
            )

        page_texts: list[str] = []
        for page in reader.pages:
            extracted = (page.extract_text() or "").strip()
            if extracted:
                page_texts.append(extracted)

        text = "\n\n".join(page_texts).strip()
        if not text:
            raise ValueError(
                f"No selectable text could be extracted from '{filename}'. "
                "If this is a scanned image PDF, please copy/paste the text manually."
            )

        return text, {
            "filename": filename,
            "file_type": "PDF",
            "pages": len(reader.pages),
            "characters": len(text),
        }

    raise ValueError(f"Unsupported file type '{suffix or 'unknown'}'. Please upload a .txt or .pdf file.")


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded text bytes using UTF-8 with latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def list_asset_images(assets_dir: Path) -> list[Path]:
    """Return sorted image file paths (.png, .jpg, .jpeg) in ``assets_dir``."""
    if not assets_dir.exists() or not assets_dir.is_dir():
        return []

    return sorted(
        (
            path
            for path in assets_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )
