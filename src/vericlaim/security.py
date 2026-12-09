"""Input file security validation: path traversal defense, size limits, and magic bytes."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeET

from vericlaim.config import ALLOWED_ALL_EXTENSIONS, ALLOWED_MIME_BY_EXTENSION


@dataclass(frozen=True)
class FileValidationResult:
    """Result of validating an attachment or uploaded claim file."""

    is_valid: bool
    resolved_path: Path | None
    extension: str
    detected_mime: str | None
    size_bytes: int
    error_code: str | None = None
    reason: str | None = None


def safe_resolve_path(
    base_dir: Path,
    relative_path: str,
    allowed_roots: tuple[Path, ...] | None = None,
) -> Path:
    """Resolve a relative attachment path safely within authorized root directories.

    Rejects absolute paths, null bytes, and path-traversal attempts escaping allowed_roots.
    """
    if not relative_path or "\x00" in relative_path:
        raise ValueError("Chemin de fichier vide ou contenant des octets nuls.")

    candidate_input = Path(relative_path)
    if candidate_input.is_absolute() or candidate_input.drive:
        raise ValueError(f"Chemin absolu interdit: {relative_path}")

    roots = tuple(root.resolve() for root in (allowed_roots or (base_dir,)))
    resolved = (base_dir / candidate_input).resolve()

    for root in roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue

    raise ValueError(f"Traversee de repertoire detectee et bloquee pour '{relative_path}'.")


def _check_magic_signature(ext: str, header: bytes, path: Path) -> tuple[bool, str | None]:
    """Verify file content signature matches declared extension."""
    if ext == ".pdf":
        if not header.startswith(b"%PDF-"):
            return False, "Signature PDF invalide (en-tete %PDF- absent)."
        return True, None

    if ext == ".png":
        if not header.startswith(b"\x89PNG\r\n\x1a\n"):
            return False, "Signature PNG invalide."
        return True, None

    if ext in {".jpg", ".jpeg"}:
        if not header.startswith(b"\xff\xd8\xff"):
            return False, "Signature JPEG invalide."
        return True, None

    if ext == ".webp":
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WEBP":
            return False, "Signature WEBP invalide."
        return True, None

    if ext == ".svg":
        try:
            raw_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return False, "Fichier SVG non UTF-8."
        lowered = raw_text.lstrip().lower()
        if not (lowered.startswith("<svg") or lowered.startswith("<?xml")):
            return False, "Contenu SVG invalide (balise <svg> ou <?xml> absente)."
        try:
            root = SafeET.fromstring(raw_text)
        except (DefusedXmlException, SafeET.ParseError) as exc:
            return False, f"XML SVG corrompu ou dangereux: {exc}"
        tag_name = root.tag.split("}")[-1].lower()
        if tag_name != "svg":
            return False, f"Racine XML inattendue '{tag_name}' pour un SVG."
        return True, None

    if ext in {".txt", ".json"}:
        if b"\x00" in header:
            return False, f"Octets nuls detectes dans un fichier texte {ext}."
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return False, f"Encodage UTF-8 invalide pour le fichier {ext}."
        return True, None

    return False, f"Extension non supportee: {ext}"


def validate_file_security(
    path: Path,
    max_bytes: int,
    declared_mime: str | None = None,
) -> FileValidationResult:
    """Validate existence, size, extension, optional MIME, and magic bytes."""
    if not path.exists() or not path.is_file():
        return FileValidationResult(
            is_valid=False,
            resolved_path=path,
            extension=path.suffix.lower(),
            detected_mime=None,
            size_bytes=0,
            error_code="invalid_input",
            reason=f"Piece jointe introuvable: {path.name}",
        )

    ext = path.suffix.lower()
    if ext not in ALLOWED_ALL_EXTENSIONS:
        return FileValidationResult(
            is_valid=False,
            resolved_path=path,
            extension=ext,
            detected_mime=None,
            size_bytes=path.stat().st_size,
            error_code="invalid_input",
            reason=f"Extension de fichier non autorisee: '{ext}'.",
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        return FileValidationResult(
            is_valid=False,
            resolved_path=path,
            extension=ext,
            detected_mime=None,
            size_bytes=size_bytes,
            error_code="low_quality",
            reason=f"Fichier vide: {path.name}",
        )

    if size_bytes > max_bytes:
        return FileValidationResult(
            is_valid=False,
            resolved_path=path,
            extension=ext,
            detected_mime=None,
            size_bytes=size_bytes,
            error_code="invalid_input",
            reason=(
                f"Taille de fichier excessive ({size_bytes} octets > limite {max_bytes} octets)."
            ),
        )

    guessed_mime, _ = mimetypes.guess_type(str(path))
    allowed_mimes = ALLOWED_MIME_BY_EXTENSION.get(ext, frozenset())
    if declared_mime and declared_mime.lower() not in allowed_mimes:
        return FileValidationResult(
            is_valid=False,
            resolved_path=path,
            extension=ext,
            detected_mime=guessed_mime,
            size_bytes=size_bytes,
            error_code="invalid_input",
            reason=f"Type MIME '{declared_mime}' incompatible avec l'extension '{ext}'.",
        )

    with path.open("rb") as handle:
        header = handle.read(64)

    sig_ok, sig_err = _check_magic_signature(ext, header, path)
    if not sig_ok:
        return FileValidationResult(
            is_valid=False,
            resolved_path=path,
            extension=ext,
            detected_mime=guessed_mime,
            size_bytes=size_bytes,
            error_code="invalid_input",
            reason=sig_err,
        )

    return FileValidationResult(
        is_valid=True,
        resolved_path=path,
        extension=ext,
        detected_mime=guessed_mime,
        size_bytes=size_bytes,
    )
