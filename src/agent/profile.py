"""Persistent user profile storage for the agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_PROFILE_DIR = Path(".agent_state") / "profiles"


def safe_session_id(session_id: str) -> str:
    """Return a filesystem-safe session identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_id.strip())
    return cleaned or "default"


class UserProfileStore:
    """JSON-backed store for distilled per-session user profile facts."""

    def __init__(self, profile_dir: str | Path = DEFAULT_PROFILE_DIR) -> None:
        self.profile_dir = Path(profile_dir)

    def profile_path(self, session_id: str) -> Path:
        """Return the profile file path for a session."""
        return self.profile_dir / f"{safe_session_id(session_id)}.json"

    def load(self, session_id: str) -> dict[str, Any]:
        """Load a user profile, returning an empty profile if none exists."""
        path = self.profile_path(session_id)
        if not path.exists():
            return {"name": None, "preferences": []}
        with path.open("r", encoding="utf-8") as profile_file:
            data = json.load(profile_file)
        return {
            "name": data.get("name"),
            "preferences": list(data.get("preferences", [])),
        }

    def save(self, session_id: str, profile: dict[str, Any]) -> None:
        """Persist a user profile."""
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        path = self.profile_path(session_id)
        with path.open("w", encoding="utf-8") as profile_file:
            json.dump(profile, profile_file, indent=2, sort_keys=True)
            profile_file.write("\n")

    def update_from_message(self, session_id: str, message: str) -> dict[str, Any]:
        """Extract simple durable facts from a message and persist them."""
        profile = self.load(session_id)
        updated = False

        name_match = re.search(r"\bmy name is\s+([A-Z][A-Za-z'-]*)", message, re.IGNORECASE)
        if name_match:
            profile["name"] = name_match.group(1).strip()
            updated = True

        preference_match = re.search(r"\bi prefer\s+(.+?)(?:[.!?]|$)", message, re.IGNORECASE)
        if preference_match:
            preference = preference_match.group(1).strip()
            if preference:
                preferences = list(profile.get("preferences", []))
                if preference not in preferences:
                    preferences.append(preference)
                    profile["preferences"] = preferences
                    updated = True

        if updated:
            self.save(session_id, profile)
        return profile

    def describe(self, session_id: str) -> str:
        """Return a concise natural-language summary of stored profile facts."""
        profile = self.load(session_id)
        facts: list[str] = []
        if profile.get("name"):
            facts.append(f"your name is {profile['name']}")
        preferences = profile.get("preferences", [])
        if preferences:
            facts.append("you prefer " + "; ".join(preferences))
        if not facts:
            return "I don't have any saved profile details about you yet."
        return "I remember that " + ", and ".join(facts) + "."


def is_profile_question(message: str) -> bool:
    """Return true when the user asks what the agent remembers about them."""
    normalized = message.lower()
    return "what do you remember about me" in normalized or "what do you know about me" in normalized
