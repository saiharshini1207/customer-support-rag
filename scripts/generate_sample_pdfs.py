#!/usr/bin/env python3
"""
Generates sample PDF documents for testing the Customer Support Knowledge Assistant.
"""

from pathlib import Path
import fitz  # PyMuPDF


def create_pdf(file_path: Path, pages_content: list[str]) -> None:
    doc = fitz.open()
    for page_text in pages_content:
        page = doc.new_page(width=595, height=842)  # A4 size
        # Insert text at top margin
        rect = fitz.Rect(50, 50, 545, 792)
        page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")
    doc.save(file_path)
    doc.close()
    print(f"Generated PDF: {file_path}")


def main() -> None:
    output_dir = Path(__file__).resolve().parent.parent / "sample_documents"
    output_dir.mkdir(parents=True, exist_ok=True)

    acme_faq = output_dir / "acme_support_faq.pdf"
    create_pdf(
        acme_faq,
        [
            (
                "Acme Enterprise Support FAQ & User Manual\n\n"
                "1. Account Security & Password Reset\n"
                "To reset your account password, visit the login page and click 'Forgot Password'. "
                "Enter your registered email address to receive a secure password reset link valid for 24 hours.\n\n"
                "2. Customer Support Operating Hours\n"
                "Our dedicated customer support team is available Monday through Friday from 9 AM to 6 PM EST. "
                "Weekend support is available for enterprise tier customers via priority ticket routing.\n\n"
                "3. Contacting Support\n"
                "You can reach our help desk via email at support@acme.example.com or via live chat in the user dashboard."
            ),
            (
                "Acme Enterprise Support FAQ - Page 2\n\n"
                "4. Return and Refund Policy\n"
                "Products purchased directly from Acme can be returned within 30 days of purchase in original packaging "
                "for a full refund. Refunds are processed to the original payment method within 5 to 7 business days after receipt.\n\n"
                "5. Shipping and Delivery\n"
                "Standard domestic shipping takes 3 to 5 business days. Express 2-day shipping is available at checkout. "
                "Tracking information is automatically emailed upon order dispatch.\n\n"
                "6. Hardware Warranty\n"
                "All Acme hardware devices come with a standard 1-year limited manufacturer warranty covering defects in materials "
                "and workmanship under normal use."
            ),
        ],
    )

    troubleshooting_guide = output_dir / "troubleshooting_guide.pdf"
    create_pdf(
        troubleshooting_guide,
        [
            (
                "Acme System Troubleshooting Guide\n\n"
                "Issue 1: Unable to Connect to Database\n"
                "Ensure your DATABASE_URL environment variable is properly set in .env. Verify port 5432 is accessible "
                "and PostgreSQL container is healthy using 'docker compose ps'.\n\n"
                "Issue 2: API 401 Unauthorized Error\n"
                "If API_KEY is set in your server configuration, ensure your HTTP requests include the X-API-Key header with "
                "the matching key token.\n\n"
                "Issue 3: PDF Ingestion Failure\n"
                "Only standard PDF documents containing searchable text are supported. Scanned PDFs without text layers "
                "will require OCR processing prior to upload."
            )
        ],
    )


if __name__ == "__main__":
    main()
