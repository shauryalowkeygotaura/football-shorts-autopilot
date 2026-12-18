"""Central config for football-shorts-autopilot.

Single source of truth for the niche, cadence, and voice so the whole
pipeline can be retargeted (e.g. to a basketball channel) by editing this
file alone. Secrets live in Doppler, NOT here.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
CACHE = ROOT / "cache"
OUTPUT = ROOT / "output"
PENDING = OUTPUT / "pending"   # generated-but-not-yet-uploaded (autonomous mode skips review)

# ── Niche identity ────────────────────────────────────────────────────────────
# Locked sub-niche per the research synthesis: money/scandal/underdog STORY docs.
# Highest RPM + views, scriptable from public facts, low copyright risk (no live
# match clips — we narrate over CC-licensed stills).
CHANNEL_NAME = "World Cup Vault"
SUB_NICHE = "football money / scandal / underdog stories"

# The five money angles, ranked by the synthesis (RPM x view potential).
ANGLES = [
    "money / loophole / scandal / heist",   # highest RPM AND views
    "player origin / underdog rise",
    "country / national-team story",
    "how-football-works explainer (US first-timers)",
    "ranking / prediction / debate",
]

# ── Output format targets ─────────────────────────────────────────────────────
DOC_RESOLUTION = (1920, 1080)     # 16:9 master long-form doc
SHORT_RESOLUTION = (1080, 1920)   # 9:16 vertical short

# Background per beat (drawn_scenes/, shared with vtuber-render & co):
#   mix   = Groq decides per beat: a real photo of the subject, or a code-drawn paper/sketch card
#           (numbers, verdicts, punchlines); beats with no photo get a drawn card, not a blank gradient
#   stock = photos/Pexels only (old behaviour)    drawn = every beat drawn
BROLL_MODE = os.environ.get("BROLL_MODE", "mix") if os.environ.get("BROLL_MODE", "mix") in ("mix", "stock", "drawn") else "mix"
DRAWN_STYLE = os.environ.get("DRAWN_STYLE", "auto") if os.environ.get("DRAWN_STYLE", "auto") in ("auto", "papercut", "sketch", "anatomy") else "auto"
DOC_TARGET_SEC = (300, 600)       # 5-10 min long-form
SHORT_TARGET_SEC = (25, 55)       # shorts sweet spot
SHORTS_PER_DOC = 4                # auto-slice N shorts from each doc

# ── Voice (Groq Orpheus via paralang) ────────────────────────────────────────────────────
# Authoritative documentary narrator. en-US for the high-RPM North-American
# audience the tournament unlocks.
VOICE = "daniel"   # Orpheus male: autumn/diana/hannah/austin/daniel/troy
VOICE_RATE = "+0%"   # unused by Orpheus (no speed control); kept for the narrate() signature

# ── LLM (Groq, free tier — per standing project rule, never Anthropic) ─────────
GROQ_MODEL = "qwen/qwen3.8-27b"
# Script fallback: qwen's free-tier OTPM is 1000, checked against the EXPECTED
# output before generation, so a full doc script (~2k tokens) is often refused
# outright. gpt-oss-120b has its own per-model bucket and served a 4000-token
# reservation fine (live-tested 2026-12-18). It reasons first, so it gets
# reasoning_effort=low and a bigger max_tokens.
GROQ_MODEL_SCRIPT_FALLBACK = "openai/gpt-oss-120b"
# qwen3.6-27b was removed from Groq (404 on every call until 2026-12-18, so
# every title/description shipped as the template). qwen3.8 answers short JSON
# without reasoning tokens, so broll's max_tokens=40 still works.
GROQ_MODEL_FAST = "qwen/qwen3.8-27b"

# ── YouTube upload ────────────────────────────────────────────────────────────
YT_CATEGORY_ID = "17"            # Sports
# YouTube forces API uploads from un-audited API projects to PRIVATE (policy
# since 2020-07-28), so requesting "public" just earns a "locked private"
# warning email. Default to private; flip via Doppler (YT_PRIVACY=public)
# only AFTER the one-time YouTube API compliance audit is approved.
YT_PRIVACY = os.environ.get("YT_PRIVACY", "").strip() or "private"
YT_DEFAULT_TAGS = ["FIFA World Cup 2026", "football", "soccer", "world cup"]

# ── Image sourcing (copyright-safe, free) ─────────────────────────────────────
# Wikimedia Commons (CC/public-domain). We narrate over stills + Ken-Burns,
# NOT live match footage, to stay transformative + demonetization-safe.
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
IMAGES_PER_DOC = 14              # one fresh visual per ~30-40s of narration
