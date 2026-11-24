"""Path-safe database abstraction and auto-initialization for MetroPass and NexusHub."""

from __future__ import annotations

import json
import os
import random
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator

from sqlalchemy import Engine, create_engine, inspect
from sqlalchemy.orm import Session, sessionmaker

from data.models import metropass, nexushub

SOLUTION_DIR: Path = Path(__file__).resolve().parents[2]
EXTERNAL_DATA_DIR: Path = SOLUTION_DIR / "data" / "external"
CORE_DATA_DIR: Path = SOLUTION_DIR / "data" / "core"


def get_metropass_db_path() -> Path:
    """Resolve absolute path to metropass.db (supports env override for isolated tests)."""
    env_override = os.getenv("METROPASS_DB_PATH")
    if env_override:
        return Path(env_override).resolve()
    return (EXTERNAL_DATA_DIR / "metropass.db").resolve()


def get_nexushub_db_path() -> Path:
    """Resolve absolute path to nexushub.db (supports env override for isolated tests)."""
    env_override = os.getenv("NEXUSHUB_DB_PATH")
    if env_override:
        return Path(env_override).resolve()
    return (CORE_DATA_DIR / "nexushub.db").resolve()


def get_metropass_engine(echo: bool = False) -> Engine:
    db_path = get_metropass_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", echo=echo)


def get_nexushub_engine(echo: bool = False) -> Engine:
    db_path = get_nexushub_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", echo=echo)


@contextmanager
def metropass_session() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session for metropass.db (auto-bootstraps if empty)."""
    ensure_metropass_db()
    engine = get_metropass_engine()
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        engine.dispose()


@contextmanager
def nexushub_session() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session for nexushub.db (auto-bootstraps if empty)."""
    ensure_nexushub_db()
    engine = get_nexushub_engine()
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        engine.dispose()


def seed_metropass_db(force_reset: bool = False) -> Path:
    """Initialize and populate metropass.db deterministically from JSONL seed files."""
    db_path = get_metropass_db_path()
    if force_reset and db_path.exists():
        db_path.unlink()

    engine = get_metropass_engine()
    metropass.Base.metadata.create_all(engine)

    rng = random.Random(42)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        if session.query(metropass.User).count() > 0 and not force_reset:
            return db_path

        exp_file = EXTERNAL_DATA_DIR / "metropass_experiences.jsonl"
        users_file = EXTERNAL_DATA_DIR / "metropass_users.jsonl"

        experience_rows = [
            json.loads(line)
            for line in exp_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        user_rows = [
            json.loads(line)
            for line in users_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        det_exp_ids = ["exp001", "exp002", "exp003", "exp004", "exp005", "exp006", "exp007"]
        base_dt = datetime(2026, 12, 1, 18, 0, 0)
        experiences = []
        for idx, exp_info in enumerate(experience_rows):
            exp_id = det_exp_ids[idx] if idx < len(det_exp_ids) else str(uuid.uuid4())[:6]
            experiences.append(
                metropass.Experience(
                    experience_id=exp_id,
                    title=exp_info["title"],
                    description=exp_info["description"],
                    location=exp_info["location"],
                    when=base_dt + timedelta(days=idx + 2),
                    slots_available=rng.randint(5, 25),
                    is_premium=(idx % 2 == 0),
                )
            )
        session.add_all(experiences)

        # Deterministic subscription profiles so tests & demos have predictable states
        sub_profiles = {
            "a4ab87": ("sub001", "cancelled", "basic", 4),     # Alice Kingsley (blocked)
            "f556c0": ("sub002", "active", "basic", 4),        # Bob Stone (active basic)
            "88382b": ("sub003", "active", "premium", 8),      # Cathy Bloom (active premium)
            "888fb2": ("sub004", "active", "basic", 4),        # David Noir (blocked)
            "f1f10d": ("sub005", "paused", "basic", 4),        # Eva Green (paused basic)
            "e6376d": ("sub006", "active", "premium", 8),      # Frank Ocean (active premium)
        }

        now = datetime.now()
        for u in user_rows:
            session.add(
                metropass.User(
                    user_id=u["id"],
                    full_name=u["name"],
                    email=u["email"],
                    is_blocked=u["is_blocked"],
                    created_at=now - timedelta(days=90),
                )
            )
            sub_id, status, tier, quota = sub_profiles.get(
                u["id"], (str(uuid.uuid4())[:6], "active", "basic", 4)
            )
            session.add(
                metropass.Subscription(
                    subscription_id=sub_id,
                    user_id=u["id"],
                    status=status,
                    tier=tier,
                    monthly_quota=quota,
                    started_at=now - timedelta(days=30),
                )
            )

        # Seed reservations across multiple users
        initial_reservations = [
            ("res001", "a4ab87", "exp001", "reserved"),
            ("res002", "a4ab87", "exp004", "reserved"),
            ("res003", "f556c0", "exp004", "reserved"),  # Bob Stone -> Samba Night at Lapa
            ("res004", "88382b", "exp005", "reserved"),  # Cathy Bloom -> Christ the Redeemer
            ("res005", "88382b", "exp006", "reserved"),  # Cathy Bloom -> Modern Art at MASP
            ("res006", "e6376d", "exp002", "reserved"),  # Frank Ocean -> Sunset Paddleboarding
        ]
        for res_id, uid, eid, st in initial_reservations:
            session.add(
                metropass.Reservation(
                    reservation_id=res_id,
                    user_id=uid,
                    experience_id=eid,
                    status=st,
                )
            )

        session.commit()
    finally:
        session.close()
        engine.dispose()
    return db_path


def seed_nexushub_db(force_reset: bool = False) -> Path:
    """Initialize and populate nexushub.db with MetroPass account, 16+ KB articles, and seed ticket."""
    db_path = get_nexushub_db_path()
    if force_reset and db_path.exists():
        db_path.unlink()

    engine = get_nexushub_engine()
    nexushub.Base.metadata.create_all(engine)

    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        if session.query(nexushub.Knowledge).count() >= 14 and not force_reset:
            return db_path

        account_id = "metropass"
        account = session.query(nexushub.Account).filter_by(account_id=account_id).first()
        if not account:
            account = nexushub.Account(account_id=account_id, account_name="MetroPass Card")
            session.add(account)
            session.flush()

        articles_file = EXTERNAL_DATA_DIR / "metropass_articles.jsonl"
        articles = [
            json.loads(line)
            for line in articles_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(articles) < 14:
            raise AssertionError("Knowledge base must contain at least 14 articles.")

        existing_titles = {
            row.title for row in session.query(nexushub.Knowledge).filter_by(account_id=account_id).all()
        }
        for idx, art in enumerate(articles, start=1):
            if art["title"] not in existing_titles:
                session.add(
                    nexushub.Knowledge(
                        article_id=f"kb-{idx:03d}",
                        account_id=account_id,
                        title=art["title"],
                        content=art["content"],
                        tags=art["tags"],
                    )
                )

        # Ensure initial seed user & ticket exist
        users_file = EXTERNAL_DATA_DIR / "metropass_users.jsonl"
        first_user = json.loads(users_file.read_text(encoding="utf-8").splitlines()[0])
        nexus_user = (
            session.query(nexushub.User)
            .filter_by(account_id=account_id, external_user_id=first_user["id"])
            .first()
        )
        if not nexus_user:
            nexus_user = nexushub.User(
                user_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"metropass:{first_user['id']}")),
                account_id=account_id,
                external_user_id=first_user["id"],
                user_name=first_user["name"],
            )
            session.add(nexus_user)
            session.flush()

            seed_ticket_id = "seed-ticket-001"
            session.add(
                nexushub.Ticket(
                    ticket_id=seed_ticket_id,
                    account_id=account_id,
                    user_id=nexus_user.user_id,
                    channel="chat",
                )
            )
            session.add(
                nexushub.TicketMetadata(
                    ticket_id=seed_ticket_id,
                    status="open",
                    main_issue_type="account",
                    tags="login, access",
                )
            )
            session.add(
                nexushub.TicketMessage(
                    message_id=str(uuid.uuid4()),
                    ticket_id=seed_ticket_id,
                    role=nexushub.RoleEnum.user,
                    content="I can't log in to my Metropass account.",
                )
            )

        session.commit()
    finally:
        session.close()
        engine.dispose()
    return db_path


def ensure_metropass_db() -> Path:
    db_path = get_metropass_db_path()
    if not db_path.exists():
        return seed_metropass_db(force_reset=False)
    engine = get_metropass_engine()
    try:
        insp = inspect(engine)
        if not insp.has_table("users"):
            engine.dispose()
            return seed_metropass_db(force_reset=False)
        SessionLocal = sessionmaker(bind=engine)
        with SessionLocal() as s:
            if s.query(metropass.User).count() == 0:
                engine.dispose()
                return seed_metropass_db(force_reset=False)
    finally:
        engine.dispose()
    return db_path


def ensure_nexushub_db() -> Path:
    db_path = get_nexushub_db_path()
    if not db_path.exists():
        return seed_nexushub_db(force_reset=False)
    engine = get_nexushub_engine()
    try:
        insp = inspect(engine)
        if not insp.has_table("knowledge"):
            engine.dispose()
            return seed_nexushub_db(force_reset=False)
        SessionLocal = sessionmaker(bind=engine)
        with SessionLocal() as s:
            if s.query(nexushub.Knowledge).count() < 14:
                engine.dispose()
                return seed_nexushub_db(force_reset=False)
    finally:
        engine.dispose()
    return db_path
