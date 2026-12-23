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
import time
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
SEND_ATTEMPTS = 3       # a DNS or connection failure is often gone a minute later
SEND_DELAY_S = 60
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
    # The FIRST push of the run carries the decisions; from 2026-12-22 the
    # daily run pushes a second time, with the scores, after the gate matters.
    pushed = None
    for line in lines:
        if "site_push: pushed" in line:
            pushed = datetime.strptime(line[:20], "%Y-%m-%dT%H:%M:%SZ")
            pushed = pushed.replace(tzinfo=timezone.utc)
            break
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


LEG_NAMES = {"DA": "day-ahead", "IM": "imbalance", "FX": "exchange rate"}


def _reason(skip_reason) -> str:
    """input_incomplete:2026-12-19:DA -> 'day-ahead 12-19'."""
    if not isinstance(skip_reason, str) or not skip_reason:
        return "signal not formed"
    parts = skip_reason.split(":")
    kind = parts[0]
    if kind == "after_gate":
        return "after the gate"
    day = parts[1][5:] if len(parts) > 1 else ""
    leg = LEG_NAMES.get(parts[2], parts[2]) if len(parts) > 2 else "input"
    return f"{leg} {day}".strip()


def classify(f: pd.DataFrame) -> str:
    """One forecast row (one zone, one strategy): full, partial or refused."""
    if int(f["ptu_no_action"]) == 0:
        return "full"
    if int(f["ptu_no_action"]) >= int(f["ptu"]):
        return "refused"
    return "partial"


def decisions(v1: Path, delivery_day: date) -> dict:
    """
    The trailing-bias decision of every zone for `delivery_day`, read from
    forecasts-latest.csv — what was decided, not how many files were written
    (a refusal is published too). -> {"full", "partial", "refused", "missing"}
    as lists of (zone, text).
    """
    out = {"full": [], "partial": [], "refused": [], "missing": []}
    zones = list(cfg.SETTINGS["areas"])
    path = v1 / "forecasts-latest.csv"
    if not path.exists():
        for z in zones:
            out["missing"].append((z, "no forecasts-latest.csv"))
        return out
    f = pd.read_csv(path, keep_default_na=False)
    if "strategy" not in f.columns:            # written before schema 7 tooling
        f["strategy"] = "trailing_bias"
    f = f[(f["strategy"] == "trailing_bias")
          & (f["delivery_day"] == delivery_day.isoformat())]
    for z in zones:
        row = f[f["zone"] == z]
        if row.empty:
            out["missing"].append((z, "no forecast file for the day"))
            continue
        r = row.iloc[0]
        kind = classify(r)
        decided = int(r["ptu"]) - int(r["ptu_no_action"])
        if kind == "full":
            out["full"].append((z, ""))
        elif kind == "partial":
            out["partial"].append((z, f"{decided}/{int(r['ptu'])}   "
                                      f"{_reason(r['skip_reason'])}"))
        else:
            out["refused"].append((z, _reason(r["skip_reason"])))
    return out


def decisions_section(d: dict, delivery_day: date) -> list[str]:
    out = [f"Decisions for {delivery_day:%Y-%m-%d}: {len(d['full'])} full, "
           f"{len(d['partial'])} partial, {len(d['refused'])} refused"
           + (f", {len(d['missing'])} MISSING" if d["missing"] else "")]
    for kind in ("missing", "refused", "partial"):
        for zone, text in d[kind]:
            out.append(f"  {kind:<8} {zone:<6} {text}")
    return out


def portfolio_section(v1: Path) -> list[str]:
    """The newest day of portfolio-daily.csv, zone = ALL."""
    path = v1 / "portfolio-daily.csv"
    if not path.exists():
        return ["Portfolio: no portfolio-daily.csv yet."]
    full = pd.read_csv(path)
    d = full[full["zone"] == "ALL"]
    if d.empty:
        return ["Portfolio: no scored day yet."]
    last = d["delivery_day"].max()
    rows = d[d["delivery_day"] == last]
    zones = cfg.portfolio_zones()
    present = set(full.loc[full["delivery_day"] == last, "zone"])
    missing = [z for z in zones if z not in present]
    head = f"Portfolio, delivery day {last} (EUR per MW):"
    if missing:
        head = f"{head} missing: {', '.join(missing)}"
    out = [head]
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
    # OK: the run did its job — every zone has its forecast file for tomorrow
    # and the push beat the gate. Zones the SOURCE left without a decision do
    # not make it a failure of ours, but the subject says how many.
    margin, push_line = push_margin(lines, day)
    tomorrow = day + timedelta(days=1)
    dec = decisions(OUT_DIR / "v1", tomorrow)
    if not lines:
        status = "NO RUN FOUND"
    elif dec["missing"] or margin is None or margin <= 0:
        status = (f"CHECK: {len(dec['missing'])} zone(s) without a forecast "
                  f"file, push {push_line[11:]}")
    else:
        status = "OK"
        gaps = []
        if dec["refused"]:
            gaps.append(f"{len(dec['refused'])} refused")
        if dec["partial"]:
            gaps.append(f"{len(dec['partial'])} partial")
        if gaps:
            status = f"OK, {', '.join(gaps)} (source)"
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
    body.extend(decisions_section(dec, tomorrow))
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
    # Three attempts a minute apart (2026-12-23: a DNS failure at 10:54 UTC
    # lost the day's letter). Every failure goes through the logger, so it is
    # in workflow.log and not only in the run's stdout.
    for attempt in range(1, SEND_ATTEMPTS + 1):
        try:
            send(subject, body)
        except (OSError, smtplib.SMTPException) as e:
            if attempt == SEND_ATTEMPTS:
                log.error("report: NOT sent after %d attempts: %s", attempt, e)
                raise
            log.warning("report: attempt %d of %d failed (%s), retrying in %d s",
                        attempt, SEND_ATTEMPTS, e, SEND_DELAY_S)
            time.sleep(SEND_DELAY_S)
            continue
        log.info("report: sent '%s' (attempt %d)", subject, attempt)
        return


if __name__ == "__main__":
    main()
