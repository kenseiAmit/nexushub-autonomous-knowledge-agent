"""Database-abstracted MetroPass support operation tools with validation & error handling."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from sqlalchemy import or_

from agentic.tools.db_manager import metropass_session
from data.models import metropass


def _find_user(session, identifier: str) -> Optional[metropass.User]:
    """Locate a MetroPass User by user_id, email, or case-insensitive name."""
    if not identifier or not identifier.strip():
        return None
    ident = identifier.strip()
    user = (
        session.query(metropass.User)
        .filter(
            or_(
                metropass.User.user_id == ident,
                metropass.User.email.ilike(ident),
                metropass.User.full_name.ilike(ident),
            )
        )
        .first()
    )
    if user:
        return user
    return (
        session.query(metropass.User)
        .filter(
            or_(
                metropass.User.email.ilike(f"%{ident}%"),
                metropass.User.full_name.ilike(f"%{ident}%"),
            )
        )
        .first()
    )


def lookup_metropass_user_fn(user_identifier: str) -> Dict[str, Any]:
    """Retrieve MetroPass user profile, block status, subscription, and reservations."""
    if not user_identifier or not user_identifier.strip():
        return {
            "success": False,
            "operation": "lookup_metropass_user",
            "error": "user_identifier cannot be empty. Provide user_id, email, or full name.",
            "requires_escalation": False,
        }
    try:
        with metropass_session() as session:
            user = _find_user(session, user_identifier)
            if not user:
                return {
                    "success": False,
                    "operation": "lookup_metropass_user",
                    "found": False,
                    "query": user_identifier,
                    "error": f"No MetroPass user found matching '{user_identifier}'.",
                    "requires_escalation": False,
                }

            sub = user.subscription
            reservations_out = []
            active_res_count = 0
            for res in user.reservations:
                if res.status == "reserved":
                    active_res_count += 1
                exp = res.experience
                reservations_out.append(
                    {
                        "reservation_id": res.reservation_id,
                        "status": res.status,
                        "experience_id": res.experience_id,
                        "experience_title": exp.title if exp else None,
                        "location": exp.location if exp else None,
                        "when": exp.when.isoformat() if exp and exp.when else None,
                        "is_premium": exp.is_premium if exp else None,
                    }
                )

            sub_dict = None
            if sub:
                sub_dict = {
                    "subscription_id": sub.subscription_id,
                    "status": sub.status,
                    "tier": sub.tier,
                    "monthly_quota": sub.monthly_quota,
                    "active_reservations": active_res_count,
                    "remaining_quota": max(0, sub.monthly_quota - active_res_count),
                    "started_at": sub.started_at.isoformat() if sub.started_at else None,
                    "ended_at": sub.ended_at.isoformat() if sub.ended_at else None,
                }

            return {
                "success": True,
                "operation": "lookup_metropass_user",
                "found": True,
                "user": {
                    "user_id": user.user_id,
                    "full_name": user.full_name,
                    "email": user.email,
                    "is_blocked": bool(user.is_blocked),
                },
                "subscription": sub_dict,
                "reservations": reservations_out,
                "requires_escalation": False,
            }
    except Exception as exc:
        return {
            "success": False,
            "operation": "lookup_metropass_user",
            "error": f"Database error during account lookup: {exc}",
            "requires_escalation": True,
            "escalation_reason": "Internal database error while looking up MetroPass account.",
        }


def list_metropass_experiences_fn(
    location_filter: Optional[str] = None, include_premium: bool = True
) -> Dict[str, Any]:
    """List available cultural experiences in MetroPass catalog."""
    try:
        with metropass_session() as session:
            query = session.query(metropass.Experience)
            if not include_premium:
                query = query.filter(metropass.Experience.is_premium.is_(False))
            if location_filter and location_filter.strip():
                flt = f"%{location_filter.strip()}%"
                query = query.filter(
                    or_(
                        metropass.Experience.location.ilike(flt),
                        metropass.Experience.title.ilike(flt),
                        metropass.Experience.description.ilike(flt),
                    )
                )
            rows = query.order_by(metropass.Experience.when.asc()).all()
            return {
                "success": True,
                "operation": "list_metropass_experiences",
                "count": len(rows),
                "experiences": [
                    {
                        "experience_id": e.experience_id,
                        "title": e.title,
                        "description": e.description,
                        "location": e.location,
                        "when": e.when.isoformat() if e.when else None,
                        "slots_available": e.slots_available,
                        "is_premium": bool(e.is_premium),
                    }
                    for e in rows
                ],
                "requires_escalation": False,
            }
    except Exception as exc:
        return {
            "success": False,
            "operation": "list_metropass_experiences",
            "error": f"Database error listing experiences: {exc}",
            "requires_escalation": False,
        }


def manage_subscription_fn(user_identifier: str, action: str) -> Dict[str, Any]:
    """Inspect or modify a MetroPass user's subscription (pause, cancel, reactivate, upgrade, downgrade)."""
    valid_actions = {
        "check_status",
        "pause",
        "cancel",
        "reactivate",
        "upgrade_to_premium",
        "downgrade_to_basic",
    }
    norm_action = (action or "").strip().lower()
    if norm_action not in valid_actions:
        return {
            "success": False,
            "operation": "manage_subscription",
            "error": f"Invalid action '{action}'. Must be one of {sorted(valid_actions)}.",
            "requires_escalation": False,
        }

    try:
        with metropass_session() as session:
            user = _find_user(session, user_identifier)
            if not user:
                return {
                    "success": False,
                    "operation": "manage_subscription",
                    "error": f"No MetroPass user found matching '{user_identifier}'.",
                    "requires_escalation": False,
                }

            sub = user.subscription
            if not sub:
                return {
                    "success": False,
                    "operation": "manage_subscription",
                    "error": f"User '{user.full_name}' ({user.user_id}) has no subscription record.",
                    "requires_escalation": True,
                    "escalation_reason": "Missing subscription record for registered MetroPass user.",
                }

            previous_state = {
                "status": sub.status,
                "tier": sub.tier,
                "monthly_quota": sub.monthly_quota,
            }

            if norm_action == "check_status":
                return {
                    "success": True,
                    "operation": "manage_subscription",
                    "action": norm_action,
                    "user_id": user.user_id,
                    "full_name": user.full_name,
                    "is_blocked": bool(user.is_blocked),
                    "subscription": previous_state,
                    "requires_escalation": False,
                }

            # Blocked account policy check for activation/upgrade mutations
            if user.is_blocked and norm_action in {"reactivate", "upgrade_to_premium"}:
                return {
                    "success": False,
                    "operation": "manage_subscription",
                    "action": norm_action,
                    "user_id": user.user_id,
                    "full_name": user.full_name,
                    "is_blocked": True,
                    "error": (
                        f"Account for {user.full_name} ({user.email}) is currently blocked "
                        "(is_blocked=True). Automated reactivation or upgrade is restricted."
                    ),
                    "requires_escalation": True,
                    "escalation_reason": (
                        "Blocked MetroPass account requires human Account Security verification "
                        "before reactivating or upgrading subscription."
                    ),
                }

            if norm_action == "pause":
                if sub.status == "cancelled":
                    return {
                        "success": False,
                        "operation": "manage_subscription",
                        "action": norm_action,
                        "error": "Cannot pause an already cancelled subscription. Reactivate it instead.",
                        "subscription": previous_state,
                        "requires_escalation": False,
                    }
                sub.status = "paused"
                message = "Subscription has been paused. User data and remaining credits are preserved."
            elif norm_action == "cancel":
                sub.status = "cancelled"
                sub.ended_at = datetime.now()
                message = "Subscription has been cancelled effective at the end of the current billing cycle."
            elif norm_action == "reactivate":
                sub.status = "active"
                sub.ended_at = None
                message = "Subscription has been reactivated and is now active."
            elif norm_action == "upgrade_to_premium":
                sub.status = "active"
                sub.tier = "premium"
                sub.monthly_quota = 8
                sub.ended_at = None
                message = "Subscription upgraded to Premium tier (8 experiences/month + priority access)."
            elif norm_action == "downgrade_to_basic":
                sub.tier = "basic"
                sub.monthly_quota = 4
                message = "Subscription updated to Basic tier (4 experiences/month)."

            session.flush()
            updated_state = {
                "subscription_id": sub.subscription_id,
                "status": sub.status,
                "tier": sub.tier,
                "monthly_quota": sub.monthly_quota,
            }
            return {
                "success": True,
                "operation": "manage_subscription",
                "action": norm_action,
                "user_id": user.user_id,
                "full_name": user.full_name,
                "previous_subscription": previous_state,
                "updated_subscription": updated_state,
                "message": message,
                "requires_escalation": False,
            }
    except Exception as exc:
        return {
            "success": False,
            "operation": "manage_subscription",
            "error": f"Database error managing subscription: {exc}",
            "requires_escalation": True,
            "escalation_reason": "Unexpected database error during subscription update.",
        }


def manage_reservation_fn(
    user_identifier: str,
    action: str,
    experience_identifier: Optional[str] = None,
    reservation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """List, reserve, or cancel cultural experience reservations for a MetroPass user."""
    valid_actions = {"list", "reserve", "cancel"}
    norm_action = (action or "").strip().lower()
    if norm_action not in valid_actions:
        return {
            "success": False,
            "operation": "manage_reservation",
            "error": f"Invalid action '{action}'. Must be one of {sorted(valid_actions)}.",
            "requires_escalation": False,
        }

    try:
        with metropass_session() as session:
            user = _find_user(session, user_identifier)
            if not user:
                return {
                    "success": False,
                    "operation": "manage_reservation",
                    "error": f"No MetroPass user found matching '{user_identifier}'.",
                    "requires_escalation": False,
                }

            if norm_action == "list":
                items = [
                    {
                        "reservation_id": r.reservation_id,
                        "status": r.status,
                        "experience_id": r.experience_id,
                        "experience_title": r.experience.title if r.experience else None,
                        "when": r.experience.when.isoformat() if r.experience and r.experience.when else None,
                    }
                    for r in user.reservations
                ]
                return {
                    "success": True,
                    "operation": "manage_reservation",
                    "action": "list",
                    "user_id": user.user_id,
                    "full_name": user.full_name,
                    "reservations": items,
                    "requires_escalation": False,
                }

            if norm_action == "reserve":
                if user.is_blocked:
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "user_id": user.user_id,
                        "full_name": user.full_name,
                        "is_blocked": True,
                        "error": (
                            f"Cannot create reservation: account for {user.full_name} is blocked."
                        ),
                        "requires_escalation": True,
                        "escalation_reason": "Blocked account attempted to book an experience; manual review required.",
                    }

                sub = user.subscription
                if not sub or sub.status != "active":
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "error": (
                            f"User '{user.full_name}' subscription status is "
                            f"'{sub.status if sub else 'none'}'. Active subscription required to book."
                        ),
                        "requires_escalation": False,
                    }

                if not experience_identifier or not experience_identifier.strip():
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "error": "experience_identifier (ID or title) is required to reserve an event.",
                        "requires_escalation": False,
                    }

                exp_key = experience_identifier.strip()
                exp = (
                    session.query(metropass.Experience)
                    .filter(
                        or_(
                            metropass.Experience.experience_id == exp_key,
                            metropass.Experience.title.ilike(f"%{exp_key}%"),
                        )
                    )
                    .first()
                )
                if not exp:
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "error": f"No experience found matching '{exp_key}'.",
                        "requires_escalation": False,
                    }

                active_res = [r for r in user.reservations if r.status == "reserved"]
                if any(r.experience_id == exp.experience_id for r in active_res):
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "error": f"User already holds an active reservation for '{exp.title}'.",
                        "requires_escalation": False,
                    }

                if len(active_res) >= sub.monthly_quota:
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "error": (
                            f"Monthly quota exhausted ({len(active_res)}/{sub.monthly_quota} used). "
                            "Upgrade to Premium or cancel an existing reservation."
                        ),
                        "requires_escalation": False,
                    }

                if exp.slots_available <= 0:
                    return {
                        "success": False,
                        "operation": "manage_reservation",
                        "action": "reserve",
                        "error": f"'{exp.title}' is currently sold out (0 slots available).",
                        "requires_escalation": False,
                    }

                new_res_id = str(uuid.uuid4())[:6]
                new_res = metropass.Reservation(
                    reservation_id=new_res_id,
                    user_id=user.user_id,
                    experience_id=exp.experience_id,
                    status="reserved",
                )
                exp.slots_available -= 1
                session.add(new_res)
                session.flush()

                return {
                    "success": True,
                    "operation": "manage_reservation",
                    "action": "reserve",
                    "user_id": user.user_id,
                    "full_name": user.full_name,
                    "reservation": {
                        "reservation_id": new_res_id,
                        "experience_id": exp.experience_id,
                        "experience_title": exp.title,
                        "location": exp.location,
                        "when": exp.when.isoformat() if exp.when else None,
                        "is_premium": bool(exp.is_premium),
                        "status": "reserved",
                    },
                    "remaining_quota": max(0, sub.monthly_quota - (len(active_res) + 1)),
                    "message": (
                        f"Reserved '{exp.title}' (Reservation ID: {new_res_id}). "
                        "Arrive 15 minutes early with QR code ready."
                    ),
                    "requires_escalation": False,
                }

            # norm_action == "cancel"
            target_res: Optional[metropass.Reservation] = None
            if reservation_id and reservation_id.strip():
                target_res = (
                    session.query(metropass.Reservation)
                    .filter_by(user_id=user.user_id, reservation_id=reservation_id.strip())
                    .first()
                )
            elif experience_identifier and experience_identifier.strip():
                exp_key = experience_identifier.strip().lower()
                for r in user.reservations:
                    if r.status == "reserved" and (
                        r.experience_id.lower() == exp_key
                        or (r.experience and exp_key in r.experience.title.lower())
                    ):
                        target_res = r
                        break

            if not target_res:
                return {
                    "success": False,
                    "operation": "manage_reservation",
                    "action": "cancel",
                    "error": (
                        "Could not find a matching active reservation to cancel. "
                        "Provide a valid reservation_id or experience title."
                    ),
                    "requires_escalation": False,
                }

            if target_res.status == "cancelled":
                return {
                    "success": False,
                    "operation": "manage_reservation",
                    "action": "cancel",
                    "error": f"Reservation '{target_res.reservation_id}' is already cancelled.",
                    "requires_escalation": False,
                }

            target_res.status = "cancelled"
            if target_res.experience:
                target_res.experience.slots_available += 1
            exp_title = target_res.experience.title if target_res.experience else target_res.experience_id
            session.flush()

            return {
                "success": True,
                "operation": "manage_reservation",
                "action": "cancel",
                "user_id": user.user_id,
                "full_name": user.full_name,
                "cancelled_reservation": {
                    "reservation_id": target_res.reservation_id,
                    "experience_id": target_res.experience_id,
                    "experience_title": exp_title,
                    "status": "cancelled",
                },
                "message": f"Reservation '{target_res.reservation_id}' for '{exp_title}' cancelled and slot restored.",
                "requires_escalation": False,
            }
    except Exception as exc:
        return {
            "success": False,
            "operation": "manage_reservation",
            "error": f"Database error managing reservation: {exc}",
            "requires_escalation": True,
            "escalation_reason": "Unexpected database error during reservation operation.",
        }


def process_refund_request_fn(
    user_identifier: str,
    reason: str,
    reservation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate and process refund or duplicate-charge requests per MetroPass billing policy."""
    if not reason or not reason.strip():
        return {
            "success": False,
            "operation": "process_refund_request",
            "error": "Refund reason cannot be empty.",
            "requires_escalation": False,
        }

    try:
        with metropass_session() as session:
            user = _find_user(session, user_identifier)
            if not user:
                return {
                    "success": False,
                    "operation": "process_refund_request",
                    "error": f"No MetroPass user found matching '{user_identifier}'.",
                    "requires_escalation": True,
                    "escalation_reason": "Refund requested for unverified customer identifier.",
                }

            sub = user.subscription
            reason_lower = reason.lower()

            # Policy Case 1: Venue-cancelled event with valid reservation -> eligible for automated credit/surcharge refund
            venue_cancelled = any(
                phrase in reason_lower
                for phrase in ["venue cancel", "event cancel", "organizer cancel", "cancelled by venue"]
            )
            if venue_cancelled and reservation_id:
                res = (
                    session.query(metropass.Reservation)
                    .filter_by(user_id=user.user_id, reservation_id=reservation_id.strip())
                    .first()
                )
                if res:
                    res.status = "refunded"
                    if res.experience:
                        res.experience.slots_available += 1
                    session.flush()
                    return {
                        "success": True,
                        "operation": "process_refund_request",
                        "eligible_for_auto_refund": True,
                        "refund_status": "approved_venue_cancellation",
                        "user_id": user.user_id,
                        "full_name": user.full_name,
                        "reservation_id": res.reservation_id,
                        "message": (
                            "Venue cancellation verified. Monthly experience slot restored and any "
                            "premium surcharge refund will post within 5-7 business days."
                        ),
                        "requires_escalation": False,
                    }

            # Policy Case 2: Subscription refunds, duplicate charges, or general disputes -> require Billing Support Lead escalation
            return {
                "success": True,
                "operation": "process_refund_request",
                "eligible_for_auto_refund": False,
                "refund_status": "pending_human_lead_approval",
                "user": {
                    "user_id": user.user_id,
                    "full_name": user.full_name,
                    "email": user.email,
                    "is_blocked": bool(user.is_blocked),
                },
                "subscription": {
                    "subscription_id": sub.subscription_id if sub else None,
                    "status": sub.status if sub else None,
                    "tier": sub.tier if sub else None,
                },
                "reason_recorded": reason.strip(),
                "policy_note": (
                    "Per MetroPass policy, monthly subscription refunds and billing disputes cannot be "
                    "approved autonomously and must be escalated to a Billing Support Lead."
                ),
                "requires_escalation": True,
                "escalation_reason": (
                    f"Customer '{user.full_name}' ({user.email}) requested a refund/dispute review: "
                    f"'{reason.strip()}'. Requires Billing Support Lead approval."
                ),
            }
    except Exception as exc:
        return {
            "success": False,
            "operation": "process_refund_request",
            "error": f"Database error evaluating refund request: {exc}",
            "requires_escalation": True,
            "escalation_reason": "Database error while processing refund request.",
        }


class LookupUserInput(BaseModel):
    user_identifier: str = Field(
        ...,
        description="MetroPass user_id (e.g. 'f556c0'), email address, or full name (e.g. 'Bob Stone').",
    )


class ListExperiencesInput(BaseModel):
    location_filter: Optional[str] = Field(
        default=None,
        description="Optional city, state, or keyword to filter experiences (e.g. 'Rio', 'Samba').",
    )
    include_premium: bool = Field(
        default=True,
        description="Whether to include premium experiences in results.",
    )


class ManageSubscriptionInput(BaseModel):
    user_identifier: str = Field(
        ...,
        description="MetroPass user_id, email address, or full name.",
    )
    action: Literal[
        "check_status",
        "pause",
        "cancel",
        "reactivate",
        "upgrade_to_premium",
        "downgrade_to_basic",
    ] = Field(..., description="Subscription management action to execute.")


class ManageReservationInput(BaseModel):
    user_identifier: str = Field(
        ...,
        description="MetroPass user_id, email address, or full name.",
    )
    action: Literal["list", "reserve", "cancel"] = Field(
        ...,
        description="Reservation action: 'list', 'reserve', or 'cancel'.",
    )
    experience_identifier: Optional[str] = Field(
        default=None,
        description="Experience ID (e.g. 'exp004') or title keyword (e.g. 'Samba Night', 'MASP').",
    )
    reservation_id: Optional[str] = Field(
        default=None,
        description="6-character reservation ID when cancelling a specific booking.",
    )


class ProcessRefundInput(BaseModel):
    user_identifier: str = Field(
        ...,
        description="MetroPass user_id, email address, or full name.",
    )
    reason: str = Field(
        ...,
        description="Detailed reason for the refund or billing dispute.",
    )
    reservation_id: Optional[str] = Field(
        default=None,
        description="Optional reservation ID if refund relates to a specific experience.",
    )


@tool("lookup_metropass_user", args_schema=LookupUserInput)
def lookup_metropass_user(user_identifier: str) -> Dict[str, Any]:
    """Look up a MetroPass customer's account profile, blocked status, subscription tier/quota, and reservations."""
    return lookup_metropass_user_fn(user_identifier=user_identifier)


@tool("list_metropass_experiences", args_schema=ListExperiencesInput)
def list_metropass_experiences(
    location_filter: Optional[str] = None, include_premium: bool = True
) -> Dict[str, Any]:
    """Browse available MetroPass cultural experiences, dates, locations, and available slots."""
    return list_metropass_experiences_fn(
        location_filter=location_filter, include_premium=include_premium
    )


@tool("manage_subscription", args_schema=ManageSubscriptionInput)
def manage_subscription(user_identifier: str, action: str) -> Dict[str, Any]:
    """Check status, pause, cancel, reactivate, upgrade to premium, or downgrade a MetroPass subscription."""
    return manage_subscription_fn(user_identifier=user_identifier, action=action)


@tool("manage_reservation", args_schema=ManageReservationInput)
def manage_reservation(
    user_identifier: str,
    action: str,
    experience_identifier: Optional[str] = None,
    reservation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """List, reserve, or cancel cultural experience bookings in the MetroPass database."""
    return manage_reservation_fn(
        user_identifier=user_identifier,
        action=action,
        experience_identifier=experience_identifier,
        reservation_id=reservation_id,
    )


@tool("process_refund_request", args_schema=ProcessRefundInput)
def process_refund_request(
    user_identifier: str,
    reason: str,
    reservation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate refund eligibility or log a billing dispute against MetroPass policy."""
    return process_refund_request_fn(
        user_identifier=user_identifier,
        reason=reason,
        reservation_id=reservation_id,
    )


METROPASS_TOOLS = [
    lookup_metropass_user,
    list_metropass_experiences,
    manage_subscription,
    manage_reservation,
    process_refund_request,
]
