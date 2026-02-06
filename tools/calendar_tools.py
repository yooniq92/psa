"""Calendar management tools for the calendar subagent."""

from typing import List, Optional
from datetime import datetime, timedelta
from langchain_core.tools import tool
from pydantic import BaseModel


class Event(BaseModel):
    """Calendar event model."""
    title: str
    start_time: datetime
    end_time: datetime
    attendees: List[str] = []
    location: Optional[str] = None
    description: Optional[str] = None


# Mock calendar database
CALENDAR_DB: dict[str, List[Event]] = {}


@tool
def schedule_meeting(
    title: str,
    duration_minutes: int,
    attendees: List[str],
    preferred_time: Optional[str] = None,
    location: Optional[str] = None
) -> str:
    """Schedule a new meeting on the calendar.

    Args:
        title: Meeting title
        duration_minutes: Duration in minutes
        attendees: List of attendee emails
        preferred_time: Preferred time slot (e.g., 'tomorrow at 2pm')
        location: Meeting location or video link

    Returns:
        Confirmation message with meeting details
    """
    # Simplified implementation - in production, integrate with real calendar API
    start_time = datetime.now() + timedelta(days=1, hours=14)  # Default to tomorrow 2pm
    end_time = start_time + timedelta(minutes=duration_minutes)

    event = Event(
        title=title,
        start_time=start_time,
        end_time=end_time,
        attendees=attendees,
        location=location,
    )

    date_key = start_time.strftime("%Y-%m-%d")
    if date_key not in CALENDAR_DB:
        CALENDAR_DB[date_key] = []
    CALENDAR_DB[date_key].append(event)

    return f"Successfully scheduled '{title}' for {start_time.strftime('%Y-%m-%d %H:%M')} - {end_time.strftime('%H:%M')} with {', '.join(attendees)}"


@tool
def check_availability(
    date: str,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None
) -> str:
    """Check availability for a specific time slot.

    Args:
        date: Date to check (YYYY-MM-DD)
        start_time: Optional start time (HH:MM)
        end_time: Optional end time (HH:MM)

    Returns:
        Availability status for the requested time
    """
    events = CALENDAR_DB.get(date, [])

    if not events:
        return f"You are completely free on {date}"

    busy_slots = []
    for event in events:
        busy_slots.append(f"{event.start_time.strftime('%H:%M')}-{event.end_time.strftime('%H:%M')}: {event.title}")

    return f"Busy times on {date}:\n" + "\n".join(busy_slots)


@tool
def list_events(date: Optional[str] = None, days_ahead: int = 1) -> str:
    """List upcoming calendar events.

    Args:
        date: Date to list events for (YYYY-MM-DD), defaults to today
        days_ahead: Number of days to look ahead

    Returns:
        List of upcoming events
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")

    base_date = datetime.strptime(date, "%Y-%m-%d")
    all_events = []

    for i in range(days_ahead):
        check_date = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")
        events = CALENDAR_DB.get(check_date, [])
        for event in events:
            all_events.append(f"{check_date} {event.start_time.strftime('%H:%M')}: {event.title} with {', '.join(event.attendees)}")

    if not all_events:
        return f"No events scheduled for the next {days_ahead} day(s)"

    return "Upcoming events:\n" + "\n".join(all_events)


def get_calendar_tools():
    """Get all calendar tools.

    Returns:
        List of calendar management tools
    """
    return [
        schedule_meeting,
        check_availability,
        list_events
    ]