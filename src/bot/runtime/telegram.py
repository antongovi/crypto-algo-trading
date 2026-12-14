"""Telegram messages."""

from __future__ import annotations

import os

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

    def send(self, text: str) -> None:
        """Send plain text. Errors never include the token, which is part of the address."""
        for start in range(0, len(text), MAX_LENGTH):
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{self.token}/sendMessage",
                    json={"chat_id": self.chat_id, "text": text[start : start + MAX_LENGTH],
                          "disable_web_page_preview": True},
                    timeout=20,
                )
            except requests.RequestException as exc:
                raise TelegramError(f"could not reach Telegram ({type(exc).__name__})") from None
            if not response.ok:
                raise TelegramError(f"Telegram refused the message (HTTP {response.status_code})")
