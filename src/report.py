"""
The daily e-mail report (item 32, 2026-12-18): one plain-text letter after the
daily run, to the owner.

What it says, all read from what the run already wrote — nothing is computed
here that is not already in the log or in outputs/v1:
  - the run's own lines: forecasts, scores, v1, site push, backup;
  - when the site push happened, against the day-ahead gate it had to beat;
  - every ERROR and WARNING line of the run;
  - the newest Portfolio day: the zone = ALL rows of portfolio-daily.csv.

Sent through an SMTP relay (Brevo). Host and port are in settings.json
(`report`); the login, the key and the recipient are secrets or personal and
live in .env on the server only:

    REPORT_SMTP_LOGIN=...
    REPORT_SMTP_KEY=...
    REPORT_TO=...

Run (from repo root, after the daily run; scripts/run.sh does it):
    uv run python -m src.report             # send
    uv run python -m src.report --dry-run   # print, send nothing
"""

import argparse
import os
import smtplib
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import src.config as cfg
from src.period import auction_gate
from src.publish import OUT_DIR
from src.workflow import ROOT, setup_logging

MAX_LINES = 15          # per section of errors / warnings
KEY_LINES = ("publish forecast:", "publish score:", "summary:",
             "site_push:", "backup:")


def run_lines(log_path: Path, day: date) -> list[str]:
    """The lines of today's daily run: the date and the run's slot."""
    prefix = f"{day:%Y-%m-%d}T"
    slot = f"slot {cfg.run_time_utc(day)}Z"
    out = []
    if not log_path.exists():
        return out
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix) and slot in line:
            out.append(line)
    return out


def _message(line: str) -> str:
    """The text after 'logger:' — timestamp and slot are in the section head."""
    stamp = line[11:19]
    head, sep, tail = line.partition(": ")
    if not sep:
        return line
    return f"{stamp} {tail}"


def push_margin(lines: list[str], day: date) -> tuple[float | None, str]:
    """-> (minutes before the gate or None, the line for the letter)."""
    gate = auction_gate(day + timedelta(days=1))
    pushed = None
    for line in lines:
        if "site_push: pushed" in line:
            pushed = datetime.strptime(line[:20], "%Y-%m-%dT%H:%M:%SZ")
            pushed = pushed.replace(tzinfo=timezone.utc)
    if pushed is None:
        return None, f"Site push: NOT FOUND in the log (gate {gate:%H:%M} UTC)."
    margin = (gate - pushed).total_seconds() / 60.0
    if margin < 0:
        return margin, (f"Site push: {pushed:%H:%M:%S} UTC — {-margin:.1f} min "
                        f"AFTER the gate {gate:%H:%M} UTC.")
    return margin, (f"Site push: {pushed:%H:%M:%S} UTC, {margin:.1f} min before "
                    f"the gate {gate:%H:%M} UTC.")


def forecasts_written(lines: list[str]) -> int | None:
    """How many forecast files the run wrote, from 'publish forecast: N written'."""
    for line in lines:
        if "publish forecast:" in line:
            tail = line.split("publish forecast:")[1].strip()
            return int(tail.split()[0])
    return None


def portfolio_section(v1: Path) -> list[str]:
    """The newest day of portfolio-daily.csv, zone = ALL."""
    path = v1 / "portfolio-daily.csv"
    if not path.exists():
        return ["Portfolio: no portfolio-daily.csv yet."]
    d = pd.read_csv(path)
    d = d[d["zone"] == "ALL"]
    if d.empty:
        return ["Portfolio: no scored day yet."]
    last = d["delivery_day"].max()
    rows = d[d["delivery_day"] == last]
    zones = cfg.portfolio_zones()
    out = [f"Portfolio, delivery day {last} (EUR per MW):"]
    for _, r in rows.iterrows():
        out.append(f"  {r['strategy']:<36} day {r['value']:>11.2f}   "
                   f"total {r['value_cumulative']:>11.2f}   "
                   f"zones {int(r['zones'])}/{len(zones)}   {r['pass']}")
    return out


def build(day: date) -> tuple[str, str]:
    """-> (subject, body)."""
    log_path = ROOT / cfg.path("logs") / "workflow.log"
    lines = run_lines(log_path, day)
    errors = [ln for ln in lines if " ERROR " in ln]
    warnings = [ln for ln in lines if " WARNING " in ln]

    # OK means what the run is for: every zone's decision published, and on
    # the site before the gate. Errors that a retry recovered do not change
    # that; they are counted in the subject and listed in the body.
    margin, push_line = push_margin(lines, day)
    written = forecasts_written(lines)
    n_zones = len(cfg.SETTINGS["areas"])
    if not lines:
        status = "NO RUN FOUND"
    elif written == n_zones and margin is not None and margin > 0:
        status = "OK"
    else:
        status = f"CHECK: {written} of {n_zones} forecasts, push {push_line[11:]}"
    if lines and errors:
        status = f"{status} ({len(errors)} error lines)"
    subject = f"PowerTradingLab {day:%Y-%m-%d}: {status}"

    body = [f"Daily run {day:%Y-%m-%d}, slot {cfg.run_time_utc(day)} UTC: "
            f"{len(lines)} log lines, {len(errors)} errors, "
            f"{len(warnings)} warnings.", ""]
    for key in KEY_LINES:
        for line in lines:
            if key in line:
                body.append(_message(line))
    body.append("")
    body.append(push_line)
    body.append("")
    body.extend(portfolio_section(OUT_DIR / "v1"))

    for title, group in (("Errors", errors), ("Warnings", warnings)):
        if not group:
            continue
        body.append("")
        body.append(f"{title} ({len(group)}):")
        for line in group[:MAX_LINES]:
            body.append("  " + _message(line)[:300])
        if len(group) > MAX_LINES:
            body.append(f"  ... and {len(group) - MAX_LINES} more in the log")
    return subject, "\n".join(body) + "\n"


def send(subject: str, body: str) -> None:
    load_dotenv(ROOT / ".env")
    login = os.getenv("REPORT_SMTP_LOGIN")
    key = os.getenv("REPORT_SMTP_KEY")
    to = os.getenv("REPORT_TO")
    if not login or not key or not to:
        raise RuntimeError("report: REPORT_SMTP_LOGIN, REPORT_SMTP_KEY and "
                           "REPORT_TO must be set in .env")
    settings = cfg.report_settings()
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings["from"]
    msg["To"] = to
    msg.set_content(body)
    with smtplib.SMTP(settings["smtp_host"], int(settings["smtp_port"]),
                      timeout=30) as smtp:
        smtp.starttls()
        smtp.login(login, key)
        smtp.send_message(msg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    log = setup_logging()
    today = datetime.now(timezone.utc).date()
    subject, body = build(today)
    if args.dry_run:
        print(subject)
        print()
        print(body)
        return
    send(subject, body)
    log.info("report: sent '%s'", subject)


if __name__ == "__main__":
    main()
