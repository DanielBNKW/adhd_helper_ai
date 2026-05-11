"""
Telegram bot: collect messy daily notes, send a structured evening digest (AI).
Deploy: Render Web Service + webhook. Optional CRON_SECRET for external scheduler.
"""

from __future__ import annotations

import json
import logging
import os
import zoneinfo
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import aiosqlite
import google.generativeai as genai
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Header, HTTPException, Request, Response
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("adhd_bot")

DB_PATH = Path(os.getenv("SQLITE_PATH", "data/notes.db"))


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        log.warning("Invalid int for %s=%r, using %s", name, raw, default)
        return default


@dataclass
class Settings:
    telegram_token: str
    gemini_api_key: str
    gemini_model: str
    digest_hour: int
    digest_minute: int
    tz_name: str
    webhook_secret: str | None
    cron_secret: str | None
    webhook_base_url: str | None

    @classmethod
    def load(cls) -> Settings:
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is required")
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is required")
        return cls(
            telegram_token=token,
            gemini_api_key=key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip(),
            digest_hour=env_int("DIGEST_HOUR", 22),
            digest_minute=env_int("DIGEST_MINUTE", 0),
            tz_name=os.getenv("TZ", "Europe/Warsaw").strip() or "UTC",
            webhook_secret=(os.getenv("WEBHOOK_SECRET") or "").strip() or None,
            cron_secret=(os.getenv("CRON_SECRET") or "").strip() or None,
            webhook_base_url=(
                (os.getenv("WEBHOOK_BASE_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip()
                or None
            ),
        )


async def db_init() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_notes_chat_created ON notes(chat_id, created_at)"
        )
        await db.commit()


async def db_add_note(chat_id: int, user_id: int, text: str) -> None:
    now = datetime.now(tz=zoneinfo.ZoneInfo("UTC")).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO notes (chat_id, user_id, text, created_at) VALUES (?, ?, ?, ?)",
            (chat_id, user_id, text.strip(), now),
        )
        await db.commit()


def _local_day_bounds_utc(tz_name: str) -> tuple[datetime, datetime]:
    tz = zoneinfo.ZoneInfo(tz_name)
    local_now = datetime.now(tz=tz)
    start_local = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    end_local = start_local + timedelta(days=1)
    return start_local.astimezone(zoneinfo.ZoneInfo("UTC")), end_local.astimezone(
        zoneinfo.ZoneInfo("UTC")
    )


async def db_fetch_today_notes(chat_id: int, tz_name: str) -> list[tuple[int, str, str]]:
    start_utc, end_utc = _local_day_bounds_utc(tz_name)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT id, text, created_at FROM notes
            WHERE chat_id = ? AND created_at >= ? AND created_at < ?
            ORDER BY id ASC
            """,
            (chat_id, start_utc.isoformat(), end_utc.isoformat()),
        )
        rows = await cur.fetchall()
        return [(int(r["id"]), str(r["text"]), str(r["created_at"])) for r in rows]


async def db_delete_note_ids(ids: list[int]) -> None:
    if not ids:
        return
    placeholders = ",".join("?" for _ in ids)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(f"DELETE FROM notes WHERE id IN ({placeholders})", ids)
        await db.commit()


async def db_distinct_chats_with_notes_today(tz_name: str) -> list[int]:
    start_utc, end_utc = _local_day_bounds_utc(tz_name)
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT DISTINCT chat_id FROM notes
            WHERE created_at >= ? AND created_at < ?
            """,
            (start_utc.isoformat(), end_utc.isoformat()),
        )
        rows = await cur.fetchall()
        return [int(r[0]) for r in rows]


DIGEST_SYSTEM = """Ты помощник для человека с СДВГ. Вечером нужно привести в порядок поток заметок за день.
Ответь на русском. Структура:
1) Краткое резюме дня (2–5 предложений).
2) Задачи: список с чекбоксами ☐, сгруппируй по смыслу (Работа / Дом / Здоровье / Прочее — только если уместно).
3) Мысли и идеи: маркированный список.
4) «На потом»: то, что явно не на сегодня.
5) Если есть риски забыть — одна строка «Напоминание».

Будь тёплым и конкретным, без морализации. Не выдумывай задач, которых не было в заметках."""


async def build_digest_text(settings: Settings, raw_lines: list[str]) -> str:
    joined = "\n".join(f"- {t}" for t in raw_lines)
    model = genai.GenerativeModel(
        settings.gemini_model,
        system_instruction=DIGEST_SYSTEM,
    )
    resp = await model.generate_content_async(
        f"Вот всё, что я накидал сегодня:\n{joined}",
        generation_config=genai.types.GenerationConfig(temperature=0.4),
    )
    try:
        return (resp.text or "").strip()
    except ValueError:
        log.warning("Gemini returned no text (safety/block?): %s", resp)
        return "Модель не смогла сформулировать текст (фильтр или пустой ответ). Попробуй /digest ещё раз или сократи заметки."


def _telegram_chunks(text: str, max_len: int = 3900) -> list[str]:
    out: list[str] = []
    rest = text
    while rest:
        if len(rest) <= max_len:
            out.append(rest)
            break
        cut = rest.rfind("\n\n", 0, max_len)
        if cut == -1:
            cut = rest.rfind("\n", 0, max_len)
        if cut == -1:
            cut = max_len
        piece = rest[:cut].strip()
        if piece:
            out.append(piece)
        rest = rest[cut:].lstrip()
    return out


async def send_digest_for_chat(
    app: Application,
    settings: Settings,
    chat_id: int,
) -> None:
    rows = await db_fetch_today_notes(chat_id, settings.tz_name)
    if not rows:
        return
    texts = [t for _, t, _ in rows]
    digest = await build_digest_text(settings, texts)
    header = f"🌙 Дайджест ({settings.tz_name}, сегодня)\n\n"
    full = header + digest
    for chunk in _telegram_chunks(full):
        await app.bot.send_message(chat_id=chat_id, text=chunk, disable_web_page_preview=True)
    await db_delete_note_ids([i for i, _, _ in rows])


async def run_all_digests(app: Application, settings: Settings) -> int:
    chats = await db_distinct_chats_with_notes_today(settings.tz_name)
    count = 0
    for chat_id in chats:
        try:
            await send_digest_for_chat(app, settings, chat_id)
            count += 1
        except Exception:
            log.exception("digest failed chat_id=%s", chat_id)
    return count


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat:
        return
    await update.effective_message.reply_text(
        "Привет. Скидывай сюда всё, что крутится в голове: задачи, мысли, хаос.\n"
        "Вечером (по настройке сервера) я соберу из этого аккуратный отчёт.\n\n"
        "Команды:\n"
        "/digest — сделать отчёт сейчас\n"
        "/peek — сколько записей за сегодня\n"
    )


async def cmd_peek(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat:
        return
    settings: Settings = context.bot_data["settings"]
    rows = await db_fetch_today_notes(update.effective_chat.id, settings.tz_name)
    await update.effective_message.reply_text(f"За сегодня записей: {len(rows)}")


async def cmd_digest(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat:
        return
    settings: Settings = context.bot_data["settings"]
    app: Application = context.application
    rows = await db_fetch_today_notes(update.effective_chat.id, settings.tz_name)
    if not rows:
        await update.effective_message.reply_text("Сегодня пока пусто — напиши пару строк, потом /digest.")
        return
    await update.effective_message.reply_text("Собираю отчёт…")
    await send_digest_for_chat(app, settings, update.effective_chat.id)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_chat or not update.effective_message or not update.effective_message.text:
        return
    text = update.effective_message.text.strip()
    if not text or text.startswith("/"):
        return
    await db_add_note(
        chat_id=update.effective_chat.id,
        user_id=update.effective_user.id if update.effective_user else 0,
        text=text,
    )
    await update.effective_message.reply_text("Принял ✓")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.load()
    await db_init()
    genai.configure(api_key=settings.gemini_api_key)

    tg = (
        Application.builder()
        .token(settings.telegram_token)
        .concurrent_updates(False)
        .build()
    )
    tg.bot_data["settings"] = settings

    tg.add_handler(CommandHandler("start", cmd_start))
    tg.add_handler(CommandHandler("digest", cmd_digest))
    tg.add_handler(CommandHandler("peek", cmd_peek))
    tg.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    await tg.initialize()
    await tg.start()

    if settings.webhook_base_url and settings.webhook_secret:
        url = f"{settings.webhook_base_url.rstrip('/')}/telegram-webhook"
        try:
            await tg.bot.set_webhook(
                url=url,
                secret_token=settings.webhook_secret,
                allowed_updates=Update.ALL_TYPES,
            )
            log.info("Webhook set to %s", url)
        except Exception:
            log.exception(
                "set_webhook failed (check TELEGRAM_BOT_TOKEN, HTTPS URL, WEBHOOK_BASE_URL). "
                "Service stays up; fix env and redeploy."
            )
    else:
        log.warning(
            "WEBHOOK_BASE_URL or WEBHOOK_SECRET missing — set them on Render, then redeploy, "
            "or set webhook manually via @BotFather / API."
        )

    scheduler: AsyncIOScheduler | None = None
    try:
        tz = zoneinfo.ZoneInfo(settings.tz_name)
    except Exception:
        tz = zoneinfo.ZoneInfo("UTC")
        log.warning("Invalid TZ %r, using UTC", settings.tz_name)

    async def scheduled_digest() -> None:
        try:
            n = await run_all_digests(tg, settings)
            log.info("Scheduled digest finished, chats=%s", n)
        except Exception:
            log.exception("Scheduled digest crashed")

    scheduler = AsyncIOScheduler(timezone=tz)
    scheduler.add_job(
        scheduled_digest,
        "cron",
        hour=settings.digest_hour,
        minute=settings.digest_minute,
        id="evening_digest",
        replace_existing=True,
    )
    scheduler.start()
    log.info(
        "Scheduler: daily digest at %02d:%02d %s",
        settings.digest_hour,
        settings.digest_minute,
        settings.tz_name,
    )

    app.state.tg = tg
    app.state.settings = settings
    app.state.scheduler = scheduler

    yield

    if scheduler:
        scheduler.shutdown(wait=False)
    await tg.stop()
    await tg.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/telegram-webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
) -> Response:
    tg: Application = request.app.state.tg
    settings: Settings = request.app.state.settings
    if settings.webhook_secret and x_telegram_bot_api_secret_token != settings.webhook_secret:
        raise HTTPException(status_code=401, detail="bad secret")

    data = json.loads((await request.body()).decode("utf-8"))
    update = Update.de_json(data, tg.bot)
    await tg.process_update(update)
    return Response(status_code=200)


@app.post("/internal/run-digest")
async def internal_run_digest(
    request: Request,
    x_cron_secret: str | None = Header(default=None),
) -> dict[str, int | str]:
    settings: Settings = request.app.state.settings
    if not settings.cron_secret or x_cron_secret != settings.cron_secret:
        raise HTTPException(status_code=401, detail="unauthorized")
    tg: Application = request.app.state.tg
    n = await run_all_digests(tg, settings)
    return {"ok": 1, "chats": n}
