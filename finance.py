
"""
Finance helpers in plain Python (no LLM).

Principle: the model writes and explains, the code computes and verifies.
  - load_portfolio / summarize : validation and allocation
  - fetch_prices               : latest prices from Yahoo Finance
  - compute_performance        : gains and annualized returns
  - risk_flags                 : rule-based portfolio risk flags
  - find_unsupported_percentages / strip_unsupported : check report numbers
  - assemble_report            : insert Python-built tables + disclaimer
"""
from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


HOLDINGS_PLACEHOLDER = "{{HOLDINGS_TABLE}}"
PERFORMANCE_PLACEHOLDER = "{{PERFORMANCE_TABLE}}"
RECOMMENDATIONS_PLACEHOLDER = "{{RECOMMENDATIONS}}"

REQUIRED_FIELDS = {
    "symbol": str,
    "sector": str,
    "quantity": (int, float),
    "purchase_price": (int, float),
    "total_invested": (int, float),
    "purchase_date": str,
}


class PortfolioError(ValueError):
    """Raised when the portfolio file is missing or invalid."""


# --------------------------------------------------------------------------
# 1. Loading and validation
# --------------------------------------------------------------------------
def load_portfolio(path) -> list[dict]:
    file = Path(path)

    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PortfolioError(f"File not found: {path}") from None
    except json.JSONDecodeError as e:
        raise PortfolioError(f"Invalid JSON: {e}") from None

    if not isinstance(data, list) or not data:
        raise PortfolioError("The portfolio must be a non-empty JSON list.")

    seen_symbols = set()
    today = date.today()

    for i, pos in enumerate(data):
        if not isinstance(pos, dict):
            raise PortfolioError(f"Position {i}: must be a JSON object.")

        for field, types in REQUIRED_FIELDS.items():
            if field not in pos:
                raise PortfolioError(
                    f"Position {i}: missing field '{field}'."
                )

            if isinstance(pos[field], bool) or not isinstance(pos[field], types):
                raise PortfolioError(
                    f"Position {i}: field '{field}' has the wrong type."
                )

        if not pos["symbol"].strip():
            raise PortfolioError(
                f"Position {i}: symbol cannot be empty."
            )

        if not pos["sector"].strip():
            raise PortfolioError(
                f"Position {i}: sector cannot be empty."
            )

        symbol = pos["symbol"].strip().upper()

        if symbol in seen_symbols:
            raise PortfolioError(
                f"Position {i}: duplicate symbol '{symbol}'."
            )

        seen_symbols.add(symbol)

        numeric_fields = [
            "quantity",
            "purchase_price",
            "total_invested",
        ]

        for field in numeric_fields:
            if not math.isfinite(pos[field]):
                raise PortfolioError(
                    f"Position {i}: '{field}' must be a finite number."
                )

        if pos["quantity"] <= 0:
            raise PortfolioError(
                f"Position {i}: quantity must be > 0."
            )

        if pos["purchase_price"] <= 0:
            raise PortfolioError(
                f"Position {i}: purchase_price must be > 0."
            )

        if pos["total_invested"] <= 0:
            raise PortfolioError(
                f"Position {i}: total_invested must be > 0."
            )

        expected_invested = round(
            pos["quantity"] * pos["purchase_price"], 2
        )

        if abs(pos["total_invested"] - expected_invested) > 0.01:
            raise PortfolioError(
                f"Position {i}: total_invested does not match "
                "quantity * purchase_price."
            )

        try:
            purchase_date = date.fromisoformat(pos["purchase_date"])
        except ValueError:
            raise PortfolioError(
                f"Position {i}: purchase_date must be YYYY-MM-DD."
            ) from None

        if purchase_date.isoformat() != pos["purchase_date"]:
            raise PortfolioError(
                f"Position {i}: purchase_date must be YYYY-MM-DD."
            )

        if purchase_date > today:
            raise PortfolioError(
                f"Position {i}: purchase_date cannot be in the future."
            )

        pos["symbol"] = symbol

    return data


def _concentration(top_weight_pct: float) -> str:
    return (
        "high" if top_weight_pct > 40
        else "moderate" if top_weight_pct > 25
        else "low"
    )


POSITION_LIMIT_PCT = 25.0
SECTOR_LIMIT_PCT = 35.0

GAP_CANDIDATES = [
    "Consumer Staples",
    "Consumer Discretionary",
    "Utilities",
    "Industrials",
    "Materials",
    "Real Estate",
    "Communication Services",
]


# --------------------------------------------------------------------------
# 2. Allocation summary
# --------------------------------------------------------------------------
def summarize(positions: list[dict]) -> dict:
    total = sum(p["total_invested"] for p in positions)

    if total <= 0:
        raise PortfolioError("Total invested amount must be positive.")

    holdings = sorted(
        (
            {
                "symbol": p["symbol"],
                "sector": p["sector"],
                "quantity": p["quantity"],
                "purchase_price": p["purchase_price"],
                "purchase_date": p["purchase_date"],
                "invested": round(p["total_invested"], 2),
                "weight_pct": round(
                    p["total_invested"] / total * 100, 2
                ),
            }
            for p in positions
        ),
        key=lambda h: -h["invested"],
    )

    by_sector: dict[str, float] = {}

    for p in positions:
        by_sector[p["sector"]] = (
            by_sector.get(p["sector"], 0.0) + p["total_invested"]
        )

    sectors = sorted(
        (
            {
                "sector": sector,
                "invested": round(value, 2),
                "weight_pct": round(value / total * 100, 2),
            }
            for sector, value in by_sector.items()
        ),
        key=lambda s: -s["invested"],
    )

    top_sector = sectors[0]["weight_pct"]

    return {
        "n_positions": len(positions),
        "n_sectors": len(sectors),
        "total_invested": round(total, 2),
        "first_purchase": min(
            p["purchase_date"] for p in positions
        ),
        "last_purchase": max(
            p["purchase_date"] for p in positions
        ),
        "largest_position": {
            "symbol": holdings[0]["symbol"],
            "weight_pct": holdings[0]["weight_pct"],
        },
        "largest_sector": {
            "sector": sectors[0]["sector"],
            "weight_pct": top_sector,
        },
        "top3_weight_pct": round(
            sum(h["weight_pct"] for h in holdings[:3]), 2
        ),
        "concentration_level": _concentration(top_sector),
        "holdings": holdings,
        "sectors": sectors,
    }


# --------------------------------------------------------------------------
# 3. Prices (Yahoo Finance)
# --------------------------------------------------------------------------
def fetch_prices(symbols) -> dict:
    """Returns {symbol: {'price': float, 'date': 'YYYY-MM-DD'} or None}."""
    unique = sorted(set(symbols))

    try:
        import yfinance as yf
    except ImportError:
        return {symbol: None for symbol in unique}

    prices: dict = {}

    for symbol in unique:
        try:
            closes = (
                yf.Ticker(symbol)
                .history(period="7d")["Close"]
                .dropna()
            )

            if not len(closes):
                prices[symbol] = None
                continue

            price = float(closes.iloc[-1])

            if not math.isfinite(price) or price <= 0:
                prices[symbol] = None
                continue

            prices[symbol] = {
                "price": round(price, 2),
                "date": closes.index[-1].strftime("%Y-%m-%d"),
            }

        except Exception:
            prices[symbol] = None

    return prices


# --------------------------------------------------------------------------
# 4. Performance
# --------------------------------------------------------------------------
def annualize(ratio: float, years: float):
    """Annualized return in %, or None if the holding period is too short."""
    if years < 0.25 or ratio <= 0:
        return None

    return round(
        (ratio ** (1 / years) - 1) * 100, 2
    )


def compute_performance(
    positions: list[dict],
    prices: dict,
    today: date | None = None,
) -> dict:

    today = today or date.today()
    rows = []
    missing = []

    for p in positions:
        quote = prices.get(p["symbol"])

        if not quote:
            if p["symbol"] not in missing:
                missing.append(p["symbol"])
            continue

        try:
            price = float(quote["price"])
            price_date = date.fromisoformat(quote["date"])

            if not math.isfinite(price) or price <= 0:
                raise ValueError("Invalid market price.")

            if price_date > today:
                raise ValueError("Price date is in the future.")

        except (KeyError, TypeError, ValueError):
            if p["symbol"] not in missing:
                missing.append(p["symbol"])
            continue

        invested = p["total_invested"]
        value = p["quantity"] * price

        years = max(
            (
                today - date.fromisoformat(p["purchase_date"])
            ).days / 365.25,
            0.0,
        )

        rows.append(
            {
                "symbol": p["symbol"],
                "sector": p["sector"],
                "price": round(price, 2),
                "price_date": quote["date"],
                "invested": round(invested, 2),
                "value": round(value, 2),
                "gain": round(value - invested, 2),
                "gain_pct": round(
                    (value / invested - 1) * 100, 2
                ),
                "annualized_pct": annualize(
                    value / invested, years
                ),
                "_years": years,
            }
        )

    if not rows:
        return {
            "available": False,
            "missing_prices": missing,
            "coverage_pct": 0.0,
        }

    total_invested = sum(r["invested"] for r in rows)
    total_value = sum(r["value"] for r in rows)

    avg_years = (
        sum(r["invested"] * r["_years"] for r in rows)
        / total_invested
    )

    for r in rows:
        r["weight_pct"] = round(
            r["value"] / total_value * 100, 2
        )
        del r["_years"]

    by_sector: dict[str, dict] = {}

    for r in rows:
        sector = r["sector"]

        s = by_sector.setdefault(
            sector,
            {"invested": 0.0, "value": 0.0},
        )

        s["invested"] += r["invested"]
        s["value"] += r["value"]

    sectors = sorted(
        (
            {
                "sector": name,
                "invested": round(v["invested"], 2),
                "value": round(v["value"], 2),
                "gain": round(
                    v["value"] - v["invested"], 2
                ),
                "gain_pct": round(
                    (v["value"] / v["invested"] - 1) * 100,
                    2,
                ),
                "weight_pct": round(
                    v["value"] / total_value * 100, 2
                ),
            }
            for name, v in by_sector.items()
        ),
        key=lambda s: -s["value"],
    )

    ranked = sorted(rows, key=lambda r: -r["value"])

    top_pos = ranked[0]
    top_sec = sectors[0]

    best = max(rows, key=lambda r: r["gain_pct"])
    worst = min(rows, key=lambda r: r["gain_pct"])
    top_gain = max(rows, key=lambda r: r["gain"])
    top_sector_gain = max(sectors, key=lambda s: s["gain"])

    coverage_pct = round(
        len(rows) / len(positions) * 100, 2
    )

    return {
        "available": True,
        "missing_prices": missing,
        "coverage_pct": coverage_pct,
        "total_invested": round(total_invested, 2),
        "total_value": round(total_value, 2),
        "total_gain": round(
            total_value - total_invested, 2
        ),
        "total_gain_pct": round(
            (total_value / total_invested - 1) * 100, 2
        ),
        "total_annualized_pct": annualize(
            total_value / total_invested,
            avg_years,
        ),
        "best_performer": {
            "symbol": best["symbol"],
            "gain_pct": best["gain_pct"],
        },
        "worst_performer": {
            "symbol": worst["symbol"],
            "gain_pct": worst["gain_pct"],
        },
        "largest_contributor": {
            "symbol": top_gain["symbol"],
            "gain": top_gain["gain"],
        },
        "largest_sector_contributor": {
            "sector": top_sector_gain["sector"],
            "gain": top_sector_gain["gain"],
        },
        "largest_position_by_value": {
            "symbol": top_pos["symbol"],
            "weight_pct": top_pos["weight_pct"],
        },
        "largest_sector_by_value": {
            "sector": top_sec["sector"],
            "weight_pct": top_sec["weight_pct"],
        },
        "top3_weight_pct": round(
            sum(r["weight_pct"] for r in ranked[:3]), 2
        ),
        "concentration_level": _concentration(
            top_sec["weight_pct"]
        ),
        "positions": sorted(
            rows, key=lambda r: -r["value"]
        ),
        "sectors": sectors,
    }


# --------------------------------------------------------------------------
# 4a. Risk flags
# --------------------------------------------------------------------------
def risk_flags(summary: dict, perf: dict) -> dict:
    """Rule-based rebalancing hints based on available facts."""

    flags: dict = {
        "position_limit_pct": POSITION_LIMIT_PCT,
        "sector_limit_pct": SECTOR_LIMIT_PCT,
        "note": (
            "Illustrative thresholds used for this report, not advice."
        ),
    }

    held_sectors = {
        s["sector"].strip().casefold()
        for s in summary["sectors"]
    }

    flags["sectors_not_held"] = [
        sector
        for sector in GAP_CANDIDATES
        if sector.casefold() not in held_sectors
    ]

    rebalancing_available = (
        perf.get("available", False)
        and not perf.get("missing_prices", [])
    )

    flags["rebalancing_available"] = rebalancing_available

    if rebalancing_available:
        flags["overweight_positions"] = [
            {
                "symbol": r["symbol"],
                "weight_pct": r["weight_pct"],
            }
            for r in perf["positions"]
            if r["weight_pct"] > POSITION_LIMIT_PCT
        ]

        flags["overweight_sectors"] = [
            {
                "sector": s["sector"],
                "weight_pct": s["weight_pct"],
            }
            for s in perf["sectors"]
            if s["weight_pct"] > SECTOR_LIMIT_PCT
        ]
    else:
        flags["overweight_positions"] = []
        flags["overweight_sectors"] = []

    return flags


def build_fact_sheet(
    positions: list[dict],
    prices: dict,
    today: date | None = None,
) -> dict:

    today = today or date.today()

    summary = summarize(positions)
    performance = compute_performance(
        positions, prices, today
    )

    return {
        "as_of": today.isoformat(),
        "currency_note": (
            "Amounts are assumed to be in US dollars "
            "(prices come from Yahoo Finance)."
        ),
        "summary": summary,
        "performance": performance,
        "risk_flags": risk_flags(
            summary, performance
        ),
    }


# --------------------------------------------------------------------------
# 4b. Recommendations
# --------------------------------------------------------------------------
def build_recommendations(facts: dict) -> list[dict]:
    """Rule-based recommendations grounded in the fact sheet."""

    perf = facts["performance"]
    flags = facts["risk_flags"]

    if not flags.get("rebalancing_available", False):
        return []

    total = perf["total_value"]

    pos_limit = flags["position_limit_pct"]
    sec_limit = flags["sector_limit_pct"]

    values = {
        r["symbol"]: r["value"]
        for r in perf["positions"]
    }

    sector_values = {
        s["sector"]: s["value"]
        for s in perf["sectors"]
    }

    recs: list[dict] = []

    for p in flags.get("overweight_positions", []):
        amount = (
            values[p["symbol"]]
            - pos_limit / 100 * total
        )

        recs.append(
            {
                "title": f"Trim {p['symbol']}",
                "text": (
                    f"its market-value weight is "
                    f"{p['weight_pct']:.2f}%, above the "
                    f"illustrative limit of {pos_limit:.2f}%. "
                    f"Moving about {amount:,.2f} USD elsewhere "
                    f"would bring it back to the limit."
                ),
            }
        )

    for s in flags.get("overweight_sectors", []):
        amount = (
            sector_values[s["sector"]]
            - sec_limit / 100 * total
        )

        recs.append(
            {
                "title": f"Reduce {s['sector']} exposure",
                "text": (
                    f"the sector weighs {s['weight_pct']:.2f}% "
                    f"of market value, above the illustrative "
                    f"limit of {sec_limit:.2f}%. Moving about "
                    f"{amount:,.2f} USD to other sectors would "
                    f"bring it back to the limit."
                ),
            }
        )

    if not recs:
        recs.append(
            {
                "title": "Keep the current allocation",
                "text": (
                    f"no position exceeds {pos_limit:.2f}% "
                    f"and no sector exceeds {sec_limit:.2f}% "
                    "of market value."
                ),
            }
        )

    gaps = flags.get("sectors_not_held", [])

    if gaps:
        recs.append(
            {
                "title": "Diversify into a sector not held",
                "text": (
                    "the portfolio has no exposure to, for example, "
                    f"{', '.join(gaps[:3])}."
                ),
            }
        )

    if perf["top3_weight_pct"] > 60:
        recs.append(
            {
                "title": "Watch the top three positions",
                "text": (
                    "together they represent "
                    f"{perf['top3_weight_pct']:.2f}% "
                    "of market value."
                ),
            }
        )

    recs.append(
        {
            "title": "Review the weights regularly",
            "text": (
                f"check them against the illustrative limits "
                f"({pos_limit:.2f}% per position, "
                f"{sec_limit:.2f}% per sector) "
                "after large price moves."
            ),
        }
    )

    return recs


def recommendations_markdown(facts: dict) -> str:
    recs = build_recommendations(facts)

    if not recs:
        return (
            "_Rebalancing recommendations are unavailable "
            "because one or more market prices are missing. "
            "Please check price coverage first._"
        )

    return "\n".join(
        f"{i}. **{r['title']}**: {r['text']}"
        for i, r in enumerate(recs, 1)
    )


# --------------------------------------------------------------------------
# 5. Verification of percentages written by the model
# --------------------------------------------------------------------------
_PCT_RE = re.compile(
    r"([+\-\u2212\u2013]?\d+(?:[.,]\d+)?)\s?%"
)


def _parse_pct(raw: str) -> tuple[float, int]:
    """Parse a percentage and preserve an explicitly written sign."""

    normalized = raw.replace("\u2212", "-").replace("\u2013", "-")
    clean = normalized.lstrip("+-").replace(",", ".")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    sign = -1 if normalized.startswith("-") else 1

    return sign * float(clean), decimals


def collect_allowed(
    facts: dict,
    extra_text: str = "",
) -> list[float]:
    """Collect percentages from facts and research notes."""

    allowed: list[float] = [0.0, 100.0]

    def walk(node):
        if isinstance(node, dict):
            for key, val in node.items():
                if (
                    key.endswith("_pct")
                    and isinstance(val, (int, float))
                    and not isinstance(val, bool)
                ):
                    allowed.append(float(val))
                else:
                    walk(val)

        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(facts)

    for match in _PCT_RE.finditer(extra_text or ""):
        value, _ = _parse_pct(match.group(1))
        allowed.append(value)

    return allowed


def _is_supported(
    value: float,
    decimals: int,
    allowed: list[float],
    explicit_sign: bool = False,
) -> bool:

    if decimals == 0:
        tolerance = 1e-9
    else:
        tolerance = 10 ** (-decimals) / 2 + 1e-9

    for candidate in allowed:
        if explicit_sign:
            if abs(candidate - value) <= tolerance:
                return True
        else:
            if abs(abs(candidate) - abs(value)) <= tolerance:
                return True

    return False


def find_unsupported_percentages(
    text: str,
    allowed: list[float],
) -> list[str]:

    bad = []

    for match in _PCT_RE.finditer(text):
        raw = match.group(1)
        value, decimals = _parse_pct(raw)

        explicit_sign = raw.startswith(
            ("+", "-", "\u2212", "\u2013")
        )

        if not _is_supported(
            value,
            decimals,
            allowed,
            explicit_sign=explicit_sign,
        ):
            bad.append(match.group(0).strip())

    return bad


def strip_unsupported(
    text: str,
    allowed: list[float],
) -> str:
    """Drop sentences containing unsupported percentages."""

    out = []

    for line in text.splitlines():
        if not find_unsupported_percentages(line, allowed):
            out.append(line)
            continue

        if re.match(
            r"\s*(?:[-*\u2022]|\d+[.)])\s",
            line,
        ):
            continue

        sentences = re.split(
            r"(?<=[.!?])\s+",
            line,
        )

        kept = [
            sentence
            for sentence in sentences
            if not find_unsupported_percentages(
                sentence, allowed
            )
        ]

        if kept:
            out.append(" ".join(kept))

    return "\n".join(out)


# --------------------------------------------------------------------------
# 5b. Verification of cited sources
# --------------------------------------------------------------------------
_URL_RE = re.compile(
    r"https?://[^\s\]\)\u3011>\"']+"
)

_ODD_CITATION_RE = re.compile(
    r"\u3010(\d+)\u2020[^\u3011]*\u3011"
)


def extract_urls(text: str) -> set[str]:
    return {
        url.rstrip(".,;")
        for url in _URL_RE.findall(text or "")
    }


def find_unknown_urls(
    text: str,
    notes: str,
) -> list[str]:
    """Find URLs in the report that are absent from research notes."""

    return sorted(
        extract_urls(text) - extract_urls(notes)
    )


def remove_lines_containing(
    text: str,
    items: list[str],
) -> str:

    return "\n".join(
        line
        for line in text.splitlines()
        if not any(item in line for item in items)
    )


_TRACKING_PARAMS = {
    ".tsrc",
    "tsrc",
    "chain_id",
    "global_content",
    "ncid",
    "ocid",
    "mc_cid",
    "mc_eid",
}

_TRACKING_PREFIXES = (
    "utm_",
    "guce",
    "fbclid",
    "gclid",
)


def _clean_url(url: str) -> str:
    parts = urlsplit(url)

    if not parts.query:
        return url

    kept = [
        (key, value)
        for key, value in parse_qsl(
            parts.query,
            keep_blank_values=True,
        )
        if (
            key not in _TRACKING_PARAMS
            and not key.startswith(_TRACKING_PREFIXES)
        )
    ]

    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(kept),
            parts.fragment,
        )
    )


def clean_tracking_params(text: str) -> str:
    """Remove tracking parameters from report URLs."""

    return _URL_RE.sub(
        lambda match: _clean_url(match.group(0)),
        text,
    )


def normalize_citations(text: str) -> str:
    """
    Convert citation markers copied from search output
    into plain [n] references.
    """

    def to_plain(match: re.Match) -> str:
        number = match.group(1)

        return (
            ""
            if number == "0"
            else f"[{number}]"
        )

    text = re.sub(
        r"\u3010(\d+)(?:\u2020[^\u3011]*)?\u3011",
        to_plain,
        text,
    )

    return re.sub(
        r"\u3010[^\u3011]*\u3011",
        "",
        text,
    )


# --------------------------------------------------------------------------
# 6. Tables and final report assembly
# --------------------------------------------------------------------------
def _money(x) -> str:
    return f"{x:,.2f}"


def _signed(x) -> str:
    return f"{x:+,.2f}"


def holdings_table(facts: dict) -> str:
    rows = [
        "| Symbol | Sector | Quantity | Purchase price | Invested | Weight (cost) |",
        "|---|---|---|---|---|---|",
    ]

    for h in facts["summary"]["holdings"]:
        rows.append(
            f"| {h['symbol']} | {h['sector']} | "
            f"{h['quantity']} | {_money(h['purchase_price'])} "
            f"| {_money(h['invested'])} "
            f"| {h['weight_pct']:.2f}% |"
        )

    rows += [
        "",
        "| Sector | Invested | Weight (cost) |",
        "|---|---|---|",
    ]

    for s in facts["summary"]["sectors"]:
        rows.append(
            f"| {s['sector']} | {_money(s['invested'])} "
            f"| {s['weight_pct']:.2f}% |"
        )

    return "\n".join(rows)


def performance_table(facts: dict) -> str:
    perf = facts["performance"]

    if not perf.get("available"):
        return (
            "_Market prices were unavailable, "
            "so no performance figures can be given._"
        )

    rows = [
        "| Symbol | Price (date) | Value | Gain | Gain % | Annualized |",
        "|---|---|---|---|---|---|",
    ]

    for r in perf["positions"]:
        ann = (
            f"{r['annualized_pct']:+.2f}%"
            if r["annualized_pct"] is not None
            else "n/a"
        )

        rows.append(
            f"| {r['symbol']} "
            f"| {_money(r['price'])} ({r['price_date']}) "
            f"| {_money(r['value'])} "
            f"| {_signed(r['gain'])} "
            f"| {r['gain_pct']:+.2f}% "
            f"| {ann} |"
        )

    total_ann = perf["total_annualized_pct"]

    total_ann_txt = (
        f"{total_ann:+.2f}%"
        if total_ann is not None
        else "n/a"
    )

    rows.append(
        f"| **Total** | "
        f"| **{_money(perf['total_value'])}** "
        f"| **{_signed(perf['total_gain'])}** "
        f"| **{perf['total_gain_pct']:+.2f}%** "
        f"| {total_ann_txt} |"
    )

    rows += [
        "",
        "| Sector | Value | Gain | Gain % | Weight (value) |",
        "|---|---|---|---|---|",
    ]

    for s in perf["sectors"]:
        rows.append(
            f"| {s['sector']} "
            f"| {_money(s['value'])} "
            f"| {_signed(s['gain'])} "
            f"| {s['gain_pct']:+.2f}% "
            f"| {s['weight_pct']:.2f}% |"
        )

    rows.append("")
    rows.append(
        f"_Price coverage: {perf['coverage_pct']:.2f}% "
        "of portfolio positions._"
    )

    if perf["missing_prices"]:
        rows.append(
            f"_Price unavailable for: "
            f"{', '.join(perf['missing_prices'])} "
            "(excluded from performance totals)._"
        )

    return "\n".join(rows)


DISCLAIMER = (
    "\n\n---\n"
    "*Educational project, not financial advice. "
    "Tables are computed by Python from the portfolio file "
    "and Yahoo Finance prices; amounts are assumed to be in "
    "US dollars; dividends, fees and taxes are ignored. "
    "Web sources are cited but their content is not verified.*\n"
)


def assemble_report(
    text: str,
    facts: dict,
) -> str:
    """
    Replace placeholders with Python-built tables.
    Append missing sections if the model forgot them.
    """

    holdings = holdings_table(facts)
    performance = performance_table(facts)
    recommendations = recommendations_markdown(facts)

    if HOLDINGS_PLACEHOLDER in text:
        text = text.replace(
            HOLDINGS_PLACEHOLDER,
            holdings,
        )
    else:
        text += (
            "\n\n## Appendix: holdings\n\n"
            + holdings
        )

    if PERFORMANCE_PLACEHOLDER in text:
        text = text.replace(
            PERFORMANCE_PLACEHOLDER,
            performance,
        )
    else:
        text += (
            "\n\n## Appendix: performance\n\n"
            + performance
        )

    if RECOMMENDATIONS_PLACEHOLDER in text:
        text = text.replace(
            RECOMMENDATIONS_PLACEHOLDER,
            recommendations,
        )
    else:
        text += (
            "\n\n## Appendix: recommendations\n\n"
            + recommendations
        )

    return text.strip() + DISCLAIMER
