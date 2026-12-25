"""Rule-based pre-filter (no LLM): titles, location/remote, dealbreakers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from temutesenta.profile import Profile

# Applied to both job titles and profile titles so "ML Engineer" matches
# "Machine Learning Engineer", "SWE" matches "Software Engineer", etc.
_SYNONYMS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bmachine learning\b"), "ml"),
    (re.compile(r"\bartificial intelligence\b"), "ai"),
    (re.compile(r"\bswe\b"), "software engineer"),
    (re.compile(r"\bsde\b"), "software engineer"),
    (re.compile(r"\bsoftware development engineer\b"), "software engineer"),
    (re.compile(r"\bsr\b"), "senior"),
    (re.compile(r"\bjr\b"), "junior"),
    (re.compile(r"\bfront end\b"), "frontend"),
    (re.compile(r"\bback end\b"), "backend"),
    (re.compile(r"\bfull stack\b"), "fullstack"),
]
_NON_WORD = re.compile(r"[^a-z0-9+#]+")

# --- United States detection -------------------------------------------------------
# Job feeds write US locations many ways: "San Francisco, CA", "USA - Remote",
# "US, CA, Santa Clara", "New York City". A profile location of "United States" /
# "USA" / "US" uses this instead of a plain substring match.
_US_ALIASES = {"united states", "united states of america", "usa", "us", "u.s.", "u.s.a."}
_US_STATES = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|"
    "Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|"
    "Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|"
    "New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|"
    "Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|"
    "Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming|District of Columbia"
)
# Two-letter codes after a comma ("Austin, TX"). IN and DE are left out because feeds
# also use them for India and Germany.
_US_CODES = (
    "AL|AK|AZ|AR|CA|CO|CT|FL|GA|HI|ID|IL|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|"
    "NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)
_US_CITIES = (
    "San Francisco|SF Bay Area|Bay Area|Silicon Valley|Palo Alto|Mountain View|Menlo Park|"
    "Sunnyvale|San Jose|Santa Clara|Redwood City|Seattle|Bellevue|Redmond|Boston|Cambridge, MA|"
    "Austin|Chicago|Los Angeles|San Diego|Denver|Boulder|Atlanta|Miami|Dallas|Houston|"
    "Pittsburgh|Philadelphia|Portland|Salt Lake City|Washington,? D\\.?C|NYC|New York City|"
    "Brooklyn|Manhattan|Raleigh|Durham|Nashville|Minneapolis|Detroit|Phoenix"
)
_US_RE = re.compile(
    rf"\bUnited States\b|\bUSA\b|\b(?:{_US_STATES})\b|\b(?:{_US_CITIES})\b", re.IGNORECASE
)
# Case-sensitive: uppercase "US"/"U.S." and state codes after a comma ("Austin, TX"),
# so the English word "us" doesn't count.
_US_CASED_RE = re.compile(rf"\bUS\b|\bU\.S\.|,\s*(?:{_US_CODES})\b")
# Words that say nothing about the country ("Remote", "Hybrid", "Anywhere").
_PLACELESS = re.compile(
    r"\b(remote|hybrid|anywhere|work from home|wfh|flexible|global|worldwide|"
    r"in[- ]office|onsite|on-site)\b|[^a-z]+",
    re.IGNORECASE,
)


def is_us_location(location: str | None) -> bool:
    """Does the location string name a place in the United States?"""
    if not location:
        return False
    return bool(_US_CASED_RE.search(location) or _US_RE.search(location))


def is_placeless(location: str | None) -> bool:
    """True if the location names no place at all (e.g. "Remote", "Anywhere", empty)."""
    return not _PLACELESS.sub("", location or "").strip()


def location_matches(location: str | None, wanted: list[str]) -> bool:
    """Does the job location match any profile location?"""
    loc = location or ""
    for w in (x.strip() for x in wanted):
        if not w:
            continue
        if w.lower() in _US_ALIASES:
            if is_us_location(loc):
                return True
        elif w.lower() in loc.lower():
            return True
    return False


@dataclass
class RuleResult:
    """Whether a job passed, and why not (human-readable reasons)."""

    passed: bool
    reasons: list[str] = field(default_factory=list)


def title_words(title: str) -> set[str]:
    """Normalized word set of a title (lowercase, synonyms applied, plural 's' dropped)."""
    t = " " + _NON_WORD.sub(" ", title.lower().replace("-", " ")) + " "
    for pat, repl in _SYNONYMS:
        t = pat.sub(repl, t)
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in t.split()}


def title_matches(job_title: str, wanted: list[str]) -> str | None:
    """Return the first wanted title whose words all appear in the job title."""
    job = title_words(job_title)
    for w in wanted:
        words = title_words(w)
        if words and words <= job:
            return w
    return None


def _word(kw: str) -> re.Pattern[str]:
    return re.compile(r"\b" + re.escape(kw.strip()) + r"\b", re.IGNORECASE)


def apply_rules(
    title: str, location: str | None, remote: bool, description: str, profile: Profile
) -> RuleResult:
    """Apply profile.yaml filters to one job."""
    reasons: list[str] = []

    if profile.titles and not title_matches(title, profile.titles):
        reasons.append("title doesn't match your titles")
    for kw in profile.exclude_titles:
        if kw.strip() and _word(kw).search(title):
            reasons.append(f"title contains '{kw}'")

    if profile.remote_only and not remote:
        reasons.append("not remote")
    elif profile.locations:
        # A remote job still has to be in your locations, unless it names no place at
        # all ("Remote"), which remote_ok allows.
        loc_ok = location_matches(location, profile.locations)
        if not loc_ok and not (remote and profile.remote_ok and is_placeless(location)):
            reasons.append(f"location '{location or 'unknown'}' not in your locations")
    elif remote and not profile.remote_ok:
        reasons.append("remote roles disabled")

    haystack = f"{title}\n{description}"
    for phrase in profile.dealbreakers:
        if phrase.strip() and _word(phrase).search(haystack):
            reasons.append(f"dealbreaker: '{phrase}'")

    return RuleResult(passed=not reasons, reasons=reasons)
