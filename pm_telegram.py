"""Telegram: alerts, commands, and a state backup kept as a pinned file in your own chat.

Why the backup: Render's free disk is wiped on every deploy/restart. The bot packs its statistics, signal log and virtual wallet
into one small gzip file every few minutes, sends it to your chat and pins it; on start it reads the pinned file back.
Only chats listed in TELEGRAM_CHAT_ID can send commands. The bot token never appears in logs.
"""
import asyncio
import gzip
import json
import logging
from typing import Awaitable, Callable, List, Optional

import httpx

from pm_config import CFG

log = logging.getLogger("telegram")
logging.getLogger("httpx").setLevel(logging.WARNING)      # httpx logs full request URLs, which contain the bot token
logging.getLogger("httpcore").setLevel(logging.WARNING)

BACKUP_NAME = "bot_state.json.gz"
Handler = Callable[[str, List[str], str], Awaitable[Optional[str]]]


def scrub(text: str) -> str:
    return text.replace(CFG.tg_token, "bot***") if CFG.tg_token else text


class Telegram:
    def __init__(self, http: Optional[httpx.AsyncClient] = None):
        self.http = http or httpx.AsyncClient(timeout=30.0)
        self.base = f"https://api.telegram.org/bot{CFG.tg_token}"
        self.diag = {"sent": 0, "errors": 0, "last_error": None, "backup_ok": None, "backup_at": 0.0, "backup_msg": None}

    async def aclose(self):
        await self.http.aclose()

    async def _call(self, method: str, **kw) -> Optional[dict]:
        try:
            r = await self.http.post(f"{self.base}/{method}", **kw)
            j = r.json()
            if not j.get("ok"):
                raise RuntimeError(str(j.get("description"))[:150])
            return j.get("result")
        except Exception as e:      # noqa: BLE001
            self.diag["errors"] += 1
            self.diag["last_error"] = scrub(repr(e))[:150]
            log.warning("telegram %s failed: %s", method, self.diag["last_error"])
            return None

    async def send(self, text: str, chats: Optional[List[str]] = None) -> bool:
        if not CFG.tg_on:
            return False
        ok = True
        for chat in chats or CFG.tg_chats:
            for i in range(0, len(text), 3900):                      # Telegram limit is 4096 characters
                res = await self._call("sendMessage", json={"chat_id": chat, "text": text[i:i + 3900],
                                                            "disable_web_page_preview": True})
                ok = ok and res is not None
                self.diag["sent"] += 1 if res else 0
        return ok

    async def send_document(self, chat: str, filename: str, data: bytes, caption: str = "") -> Optional[dict]:
        return await self._call("sendDocument", data={"chat_id": chat, "caption": caption[:900]},
                                files={"document": (filename, data, "application/octet-stream")})

    # ---- commands ----
    async def poll_loop(self, handler: Handler):
        if not CFG.tg_on:
            return
        offset = None
        allowed = set(CFG.tg_chats)
        while True:
            try:
                params = {"timeout": 25}
                if offset is not None:
                    params["offset"] = offset
                r = await self.http.get(f"{self.base}/getUpdates", params=params, timeout=40.0)
                if r.status_code != 200:
                    raise RuntimeError(f"getUpdates HTTP {r.status_code}")
                for u in r.json().get("result", []):
                    offset = u["update_id"] + 1
                    msg = u.get("message") or {}
                    chat = str((msg.get("chat") or {}).get("id"))
                    text = (msg.get("text") or "").strip()
                    if chat not in allowed or not text.startswith("/"):
                        continue
                    parts = text.split()
                    cmd = parts[0].split("@")[0].lower()
                    reply = await handler(cmd, parts[1:], chat)
                    if reply:
                        await self.send(reply, [chat])
            except asyncio.CancelledError:
                raise
            except Exception as e:      # noqa: BLE001
                self.diag["last_error"] = scrub(repr(e))[:150]
                await asyncio.sleep(10)

    # ---- state backup ----
    @staticmethod
    def pack(state: dict) -> bytes:
        return gzip.compress(json.dumps(state, separators=(",", ":"), default=str).encode("utf-8"), 6)

    @staticmethod
    def unpack(blob: bytes) -> dict:
        return json.loads(gzip.decompress(blob).decode("utf-8"))

    async def backup(self, state: dict) -> bool:
        """Send the state file to the first chat, pin it, and remove the previous copy so only the latest remains."""
        if not CFG.tg_on:
            return False
        chat = CFG.tg_chats[0]
        res = await self.send_document(chat, BACKUP_NAME, self.pack(state), "state backup (pinned; do not unpin or delete)")
        if not res:
            self.diag["backup_ok"] = False
            return False
        new_id = res.get("message_id")
        await self._call("pinChatMessage", json={"chat_id": chat, "message_id": new_id, "disable_notification": True})
        old = self.diag.get("backup_msg")
        if old and old != new_id:
            await self._call("deleteMessage", json={"chat_id": chat, "message_id": old})
        self.diag.update(backup_ok=True, backup_msg=new_id)
        import time as _t
        self.diag["backup_at"] = _t.time()
        return True

    async def restore(self) -> Optional[dict]:
        """Read the pinned backup file of the first chat; None if there is none or it cannot be read."""
        if not CFG.tg_on:
            return None
        chat = CFG.tg_chats[0]
        info = await self._call("getChat", json={"chat_id": chat})
        pinned = (info or {}).get("pinned_message") or {}
        doc = pinned.get("document") or {}
        if doc.get("file_name") != BACKUP_NAME or not doc.get("file_id"):
            return None
        f = await self._call("getFile", json={"file_id": doc["file_id"]})
        if not f or not f.get("file_path"):
            return None
        try:
            r = await self.http.get(f"https://api.telegram.org/file/bot{CFG.tg_token}/{f['file_path']}", timeout=60.0)
            r.raise_for_status()
            state = self.unpack(r.content)
        except Exception as e:      # noqa: BLE001
            self.diag["last_error"] = scrub(repr(e))[:150]
            return None
        self.diag["backup_msg"] = pinned.get("message_id")
        return state if isinstance(state, dict) else None
