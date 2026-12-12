"""Letter document generation, compliance validation, and artifact storage.

Orchestrates the pipeline: validate -> render DOCX -> convert PDF -> store.
Every artifact is immutable — new versions create new records, never overwrite.

Compliance validation must pass BEFORE any letter content is rendered,
stored, or returned to a client.
"""

import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from docform import DocxTemplate
from sqlalchemy.orm import Session

from app.models.letter import DisputeLetter, LetterStatus, LetterType
from app.schemas.ai import DisputeLetterDraft, DisputeLetterRequest
from app.services.compliance.base import ComplianceResult
from app.services.compliance.validator import CROAComplianceValidator
from app.services.pdf_service import GotenbergPdfService

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).parent.parent / "templates" / "disputes"


class ComplianceGateError(Exception):
    """Raised when an operation requires compliance_status == 'passed'."""

    def __init__(
        self, message: str = "Letter has not passed compliance validation"
    ):
        self.message = message
        super().__init__(self.message)


class LetterService:
    """Orchestrates letter generation, compliance validation, and storage.

    Every public method that touches letter content enforces the compliance
    gate: no content is rendered, stored, or returned unless the draft's
    compliance_status is "passed".
    """

    def __init__(
        self,
        storage_path: str,
        gotenberg_url: str,
        compliance_validator: CROAComplianceValidator | None = None,
        pdf_service: GotenbergPdfService | None = None,
    ) -> None:
        self._storage_path = Path(storage_path)
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._validator = compliance_validator or CROAComplianceValidator()
        self._pdf_service = pdf_service or GotenbergPdfService(gotenberg_url)

    def validate_draft(
        self, draft: DisputeLetterDraft
    ) -> tuple[DisputeLetterDraft, ComplianceResult]:
        """Run compliance validation on a draft.

        Sets compliance_status to 'passed' or 'failed' on the returned draft.
        Returns a (draft_copy, ComplianceResult) tuple.
        """
        result = self._validator.validate_draft(draft)
        updated = draft.model_copy(
            update={
                "compliance_status": "passed" if result.passed else "failed"
            }
        )
        return updated, result

    def render_letter(
        self,
        draft: DisputeLetterDraft,
        request: DisputeLetterRequest,
        instance_id: uuid.UUID,
        user_id: str,
        db: Session,
    ) -> DisputeLetter:
        """Render a validated draft into a DOCX artifact and store it.

        Raises ComplianceGateError if compliance_status is not 'passed'.
        Creates an immutable letter version — never overwrites prior artifacts.
        Encrypts PII fields (sender_name, sender_address, recipient_address)
        at rest via EncryptedString on the DisputeLetter model.
        """
        if draft.compliance_status != "passed":
            raise ComplianceGateError()

        # Determine next version number
        existing_count = (
            db.query(DisputeLetter)
            .filter(DisputeLetter.instance_id == instance_id)
            .count()
        )
        version = existing_count + 1

        # Generate unique artifact paths
        letter_id = uuid.uuid4()
        artifact_dir = self._storage_path / str(instance_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        docx_filename = f"{letter_id}_v{version}.docx"
        docx_path = artifact_dir / docx_filename

        # Render DOCX from template
        self._render_docx(draft, request, docx_path)

        # Create DB record — PII columns use EncryptedString (auto-encrypted)
        letter = DisputeLetter(
            id=letter_id,
            instance_id=instance_id,
            user_id=user_id,
            letter_type=LetterType(draft.letter_type),
            version=version,
            content={
                "sections": [s.model_dump() for s in draft.sections],
                "subject_line": draft.subject_line,
                "legal_citations": draft.legal_citations,
                "summary": draft.summary,
            },
            docx_path=str(docx_path),
            status=LetterStatus.COMPLIANCE_PASSED,
            sender_name=request.user_name,
            sender_address=request.user_address,
            recipient_address=draft.recipient_info.address,
        )

        db.add(letter)
        db.commit()
        db.refresh(letter)

        logger.info(
            "Rendered letter %s v%d for instance %s",
            letter_id,
            version,
            instance_id,
        )

        return letter

    def export_pdf(
        self, letter_id: uuid.UUID, db: Session
    ) -> DisputeLetter:
        """Convert a letter's DOCX to PDF via Gotenberg and store it.

        Raises ComplianceGateError if letter has not passed compliance.
        Raises ValueError if the letter has no DOCX artifact or doesn't exist.
        """
        letter = (
            db.query(DisputeLetter)
            .filter(DisputeLetter.id == letter_id)
            .first()
        )

        if letter is None:
            raise ValueError(f"Letter {letter_id} not found")

        if letter.status not in (
            LetterStatus.COMPLIANCE_PASSED,
            LetterStatus.EXPORTED,
        ):
            raise ComplianceGateError(
                f"Letter status is '{letter.status.value}', "
                "compliance validation must pass before export"
            )

        if not letter.docx_path:
            raise ValueError(f"Letter {letter_id} has no DOCX artifact")

        # Convert to PDF
        pdf_filename = Path(letter.docx_path).stem + ".pdf"
        pdf_path = Path(letter.docx_path).parent / pdf_filename

        self._pdf_service.convert_docx_to_pdf(
            docx_path=letter.docx_path,
            pdf_path=str(pdf_path),
        )

        # Update record
        letter.pdf_path = str(pdf_path)
        letter.status = LetterStatus.EXPORTED
        db.commit()
        db.refresh(letter)

        logger.info("Exported PDF for letter %s at %s", letter_id, pdf_path)

        return letter

    def get_letter(
        self, letter_id: uuid.UUID, db: Session
    ) -> DisputeLetter | None:
        """Retrieve a letter by ID.  Content is only safe to return if
        status indicates compliance has passed."""
        return (
            db.query(DisputeLetter)
            .filter(DisputeLetter.id == letter_id)
            .first()
        )

    def list_versions(
        self, instance_id: uuid.UUID, db: Session
    ) -> list[DisputeLetter]:
        """List all letter versions for a dispute instance, ordered by version."""
        return (
            db.query(DisputeLetter)
            .filter(DisputeLetter.instance_id == instance_id)
            .order_by(DisputeLetter.version.asc())
            .all()
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _render_docx(
        self,
        draft: DisputeLetterDraft,
        request: DisputeLetterRequest,
        output_path: Path,
    ) -> None:
        """Fill a DOCX template with draft content and save.

        Path traversal protection: output_path must be under storage_path.
        """
        # Path traversal guard
        resolved_output = output_path.resolve()
        resolved_storage = self._storage_path.resolve()
        if not str(resolved_output).startswith(str(resolved_storage)):
            raise ValueError(
                "Output path must be under the configured storage directory"
            )

        template_name = f"{draft.letter_type}.docx"
        template_path = TEMPLATE_DIR / template_name

        if not template_path.exists():
            raise FileNotFoundError(
                f"Template not found: {template_path}. "
                "Run 'python scripts/generate_templates.py' to create templates."
            )

        doc = DocxTemplate(str(template_path))

        # Pre-format sections into a single body string for the template
        body_parts = []
        for section in draft.sections:
            body_parts.append(section.content)
        body_content = "\n\n".join(body_parts)

        legal_citations_text = ", ".join(draft.legal_citations) if draft.legal_citations else ""

        # Build context for template rendering
        context = {
            "date": datetime.now(timezone.utc).strftime("%B %d, %Y"),
            "user_name": request.user_name,
            "user_address": request.user_address or "",
            "recipient_name": draft.recipient_info.name,
            "recipient_department": draft.recipient_info.department or "",
            "recipient_address": draft.recipient_info.address or "",
            "subject_line": draft.subject_line,
            "creditor_name": request.creditor_name,
            "account_number_last4": request.account_number_last4 or "N/A",
            "error_type": request.error_type,
            "body_content": body_content,
            "legal_citations_text": legal_citations_text,
            "summary": draft.summary,
        }

        doc.render(context)
        doc.save(str(output_path))
