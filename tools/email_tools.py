"""Email management tools for the email subagent."""

from typing import List, Optional
from datetime import datetime, timedelta
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class Email(BaseModel):
    """Email model."""
    subject: str
    to: List[str]
    cc: List[str] = []
    body: str
    timestamp: datetime
    is_draft: bool = True
    from_address: str = "user@example.com"


# Mock email database
EMAIL_DB: dict[str, Email] = {}
INBOX: List[Email] = []
EMAIL_COUNTER = 0


@tool
def draft_email(
    to: List[str],
    subject: str,
    body: str,
    cc: Optional[List[str]] = None
) -> str:
    """Draft a new email.

    Args:
        to: List of recipient email addresses
        subject: Email subject line
        body: Email body content
        cc: Optional CC recipients

    Returns:
        Confirmation message with draft ID
    """
    global EMAIL_COUNTER
    EMAIL_COUNTER += 1
    email_id = f"draft_{EMAIL_COUNTER}"

    email = Email(
        subject=subject,
        to=to,
        cc=cc or [],
        body=body,
        timestamp=datetime.now(),
        is_draft=True,
    )

    EMAIL_DB[email_id] = email

    return f"Email draft created with ID: {email_id}\nTo: {', '.join(to)}\nSubject: {subject}\n\nPreview:\n{body[:200]}..."


@tool
def send_email(email_id: str, confirm: bool = False) -> str:
    """Send a drafted email.

    Args:
        email_id: ID of the draft email to send
        confirm: Confirmation to send (must be True to send)

    Returns:
        Send confirmation or error message
    """
    if email_id not in EMAIL_DB:
        return f"Error: Email draft {email_id} not found"

    email = EMAIL_DB[email_id]

    if not confirm:
        return f"Please confirm sending email to {', '.join(email.to)} with subject '{email.subject}'. Set confirm=True to send."

    email.is_draft = False
    email.timestamp = datetime.now()

    # In production, integrate with real email service
    return f"Email sent successfully!\nTo: {', '.join(email.to)}\nSubject: {email.subject}\nSent at: {email.timestamp.strftime('%Y-%m-%d %H:%M')}"


@tool
def check_inbox(unread_only: bool = True, limit: int = 5) -> str:
    """Check email inbox for new messages.

    Args:
        unread_only: Show only unread emails
        limit: Maximum number of emails to return

    Returns:
        List of inbox emails
    """
    # Mock some inbox emails if empty
    if not INBOX:
        INBOX.extend([
            Email(
                subject="Team Meeting Tomorrow",
                to=["user@example.com"],
                body="Don't forget about our team meeting at 10 AM tomorrow.",
                timestamp=datetime.now() - timedelta(hours=2),
                is_draft=False,
                from_address="manager@company.com",
            ),
            Email(
                subject="Project Update Required",
                to=["user@example.com"],
                body="Please provide an update on the Q4 project status.",
                timestamp=datetime.now() - timedelta(hours=5),
                is_draft=False,
                from_address="pm@company.com",
            ),
        ])

    emails_to_show = INBOX[:limit]

    if not emails_to_show:
        return "No new emails in inbox"

    result = f"Showing {len(emails_to_show)} recent emails:\n\n"
    for i, email in enumerate(emails_to_show, 1):
        result += f"{i}. From: {email.from_address}\n"
        result += f"   Subject: {email.subject}\n"
        result += f"   Time: {email.timestamp.strftime('%Y-%m-%d %H:%M')}\n"
        result += f"   Preview: {email.body[:100]}...\n\n"

    return result


def get_email_tools():
    """Get all email tools.

    Returns:
        List of email management tools
    """
    return [
        draft_email,
        send_email,
        check_inbox
    ]