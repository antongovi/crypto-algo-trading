"""Telegram messages."""

from __future__ import annotations

import os
from typing import Any

import requests

MAX_LENGTH = 4000  # Telegram allows 4096


class TelegramError(Exception):
    pass


class Telegram:
    def __init__(self, token: str | None, chat_id: str | None) -> None:
        self.token = token
        self.chat_id = chat_id

    @classmethod
    def from_environment(cls) -> Telegram:
        return cls(os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID"))

    @property
    def configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str, rich: bool = False, link: str | None = None) -> None:
        """Send a message. `rich` text uses Telegram's HTML; `link` adds a dashboard button.

        Errors never include the token, which is part of the address.
        """
        extra: dict[str, Any] = {"parse_mode": "HTML"} if rich else {}
        if link:
            button = {"text": "📊 Open dashboard", "url": link}
            extra["reply_markup"] = {"inline_keyboard": [[button]]}
        for start in range(0, len(text), MAX_LENGTH):
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{self.token}/sendMessage",
                    json={"chat_id": self.chat_id, "text": text[start : start + MAX_LENGTH],
                          "disable_web_page_preview": True, **extra},
                    timeout=20,
                )
            except requests.RequestException as exc:
                raise TelegramError(f"could not reach Telegram ({type(exc).__name__})") from None
            if response.status_code == 400 and rich:
                # Formatting Telegram can't read: plain text beats a message that never arrives.
                self.send(text, link=link)
                return
            if not response.ok:
                raise TelegramError(f"Telegram refused the message (HTTP {response.status_code})")
