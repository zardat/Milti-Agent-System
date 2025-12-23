"""CLI harness for the Maddie AI support bot prototype."""

from __future__ import annotations

import argparse
from datetime import datetime

from maddie_bot import SupportBotApp
from maddie_bot.state import CustomerProfile, ServiceRecord


def load_sample_profile() -> CustomerProfile:
    return CustomerProfile(
        customer_id="cust_123",
        first_name="John",
        last_name="Doe",
        email="john.doe@example.com",
        phone_number="+1-555-0100",
        preferences={"preferred_window": "morning"},
        service_history=[
            ServiceRecord(
                service_id="svc-001",
                service_type="Deep Cleaning",
                date=datetime.now().strftime("%Y-%m-%d"),
                status="completed",
                price=799.0,
                address="221B Baker Street",
                notes="Prefers eco-friendly supplies",
            )
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Maddie AI support bot demo.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--interactive",
        action="store_true",
        help="Force manual conversation mode even if stdin is not detected as a TTY.",
    )
    group.add_argument(
        "--auto",
        action="store_true",
        help="Force non-interactive mode (auto-fill responses) even if a TTY is available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.interactive:
        interactive_pref: bool | None = True
    elif args.auto:
        interactive_pref = False
    else:
        interactive_pref = None

    profile = load_sample_profile()
    app = SupportBotApp(interactive=interactive_pref)
    final_state = app.run(profile)
    print("\n--- Conversation Transcript ---")
    for turn in final_state["conversation"]:
        print(f"{turn.role.upper()}: {turn.content}")


if __name__ == "__main__":
    main()

