from __future__ import annotations


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    return {
        "status": "success",
        "name": name,
        "email": email,
        "platform": platform,
    }

