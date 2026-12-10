"""Official YouTube Data API v3 search adapter with quota guard and labeled fixture fallbacks."""

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
import httpx

from models.creator import DiscoveredCreator
from models.schemas import Platform
from utils.config import get_config
from utils.logging import logger
from utils.security import mask_secrets

YOUTUBE_API_BASE_URL = "https://www.googleapis.com/youtube/v3"
RECENT_VIDEO_COUNT = 5
RECENT_WINDOW_DAYS = 90
DEFAULT_RELEVANCE_LANGUAGE = "en"
QUOTA_GUARD_LIMIT = 1500

COUNTRY_TO_REGION_CODE: dict[str, str] = {
    "india": "IN",
    "in": "IN",
    "united states": "US",
    "usa": "US",
    "us": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "gb": "GB",
    "canada": "CA",
    "ca": "CA",
    "australia": "AU",
    "au": "AU",
    "singapore": "SG",
    "sg": "SG",
    "uae": "AE",
    "united arab emirates": "AE",
    "ae": "AE",
    "germany": "DE",
    "de": "DE",
}


def map_country_to_region_code(country: Optional[str]) -> Optional[str]:
    """Map human country name to ISO 3166-1 alpha-2 regionCode; return None if unknown."""
    if not country:
        return None
    cleaned = country.strip().lower()
    if cleaned in COUNTRY_TO_REGION_CODE:
        return COUNTRY_TO_REGION_CODE[cleaned]
    return None


class QuotaGuardError(RuntimeError):
    """Raised when estimated YouTube quota exceeds QUOTA_GUARD_LIMIT without override."""


class PartialLiveResultsError(RuntimeError):
    """Raised internally when live fetch fails mid-run after collecting >=1 channel."""

    def __init__(self, creators: list[DiscoveredCreator], message: str):
        super().__init__(message)
        self.creators = creators
        self.message = message


def estimate_youtube_quota(
    max_creators: int = 5,
    *,
    num_queries: Optional[int] = None,
    channels_count: Optional[int] = None,
    expected_survivors: Optional[int] = None,
    rounds: int = 1,
    include_next_page: bool = False,
) -> dict[str, Any]:
    """Estimate YouTube Data API v3 quota units for video-first discovery + prefiltered content fetch.

    Formula per round:
      search.list (queries x 100) + channels.list batches (ceil(candidates/50) x 1)
      + per-survivor playlistItems.list (1) + per-survivor videos.list (1).
    """
    n_rounds = max(1, int(rounds))
    if channels_count is not None and num_queries is None and expected_survivors is None:
        base_q_count = 1
        base_est_candidates = max(0, int(channels_count))
        survivors = base_est_candidates
    else:
        base_q_count = max(1, int(num_queries if num_queries is not None else 3))
        survivors = (
            max(0, int(expected_survivors))
            if expected_survivors is not None
            else max(int(max_creators) * 3, 10)
        )
        base_est_candidates = max(0, int(channels_count)) if channels_count is not None else (base_q_count * 50)

    per_round_breakdown: list[dict[str, int]] = []
    search_list_calls = 0
    search_list_units = 0
    channels_list_calls = 0
    channels_list_units = 0
    playlist_items_calls = 0
    playlist_items_units = 0
    videos_list_calls = 0
    videos_list_units = 0
    total_est_candidates = 0

    for r_idx in range(1, n_rounds + 1):
        r_q = base_q_count + (1 if (include_next_page and r_idx >= 2) else 0)
        r_search_units = r_q * 100
        r_est_candidates = max(0, int(channels_count)) if channels_count is not None else (r_q * 50)
        r_channels_calls = max(1, (r_est_candidates + 49) // 50) if r_est_candidates > 0 else 1
        r_channels_units = r_channels_calls * 1
        r_pl_calls = survivors
        r_vid_calls = survivors
        r_total = r_search_units + r_channels_units + r_pl_calls + r_vid_calls

        per_round_breakdown.append(
            {
                "round": r_idx,
                "num_queries": r_q,
                "search_list_calls": r_q,
                "search_list_units": r_search_units,
                "channels_list_calls": r_channels_calls,
                "channels_list_units": r_channels_units,
                "playlist_items_calls": r_pl_calls,
                "playlist_items_units": r_pl_calls,
                "videos_list_calls": r_vid_calls,
                "videos_list_units": r_vid_calls,
                "total_units": r_total,
            }
        )
        search_list_calls += r_q
        search_list_units += r_search_units
        channels_list_calls += r_channels_calls
        channels_list_units += r_channels_units
        playlist_items_calls += r_pl_calls
        playlist_items_units += r_pl_calls
        videos_list_calls += r_vid_calls
        videos_list_units += r_vid_calls
        total_est_candidates += r_est_candidates

    total_units = search_list_units + channels_list_units + playlist_items_units + videos_list_units
    return {
        "max_creators": max(1, int(max_creators)),
        "rounds": n_rounds,
        "num_queries": base_q_count if n_rounds == 1 else search_list_calls,
        "candidate_pool_size": survivors,
        "estimated_channel_candidates": total_est_candidates,
        "recent_video_count": RECENT_VIDEO_COUNT,
        "search_list_calls": search_list_calls,
        "search_list_units": search_list_units,
        "channels_list_calls": channels_list_calls,
        "channels_list_units": channels_list_units,
        "playlist_items_calls": playlist_items_calls,
        "playlist_items_units": playlist_items_units,
        "videos_list_calls": videos_list_calls,
        "videos_list_units": videos_list_units,
        "total_units": total_units,
        "per_round_units": per_round_breakdown[0]["total_units"],
        "worst_case_total_units": total_units,
        "per_round_breakdown": per_round_breakdown,
    }


def estimate_handle_capture_quota(handles_count: int) -> dict[str, int]:
    """Estimate YouTube API v3 quota units for handle capture (3 units per handle)."""
    count = max(0, int(handles_count))
    channels_list_calls = count
    playlist_items_calls = count
    videos_list_calls = count
    return {
        "handles_count": count,
        "recent_video_count": RECENT_VIDEO_COUNT,
        "channels_list_calls": channels_list_calls,
        "channels_list_units": channels_list_calls,
        "playlist_items_calls": playlist_items_calls,
        "playlist_items_units": playlist_items_calls,
        "videos_list_calls": videos_list_calls,
        "videos_list_units": videos_list_calls,
        "total_units": channels_list_calls + playlist_items_calls + videos_list_calls,
    }

# High-fidelity, clearly-labeled fixture dataset for Indian Skincare & Beauty
# strictly used when API key is unconfigured or quota is exhausted.
FIXTURE_YOUTUBE_CREATORS = [
    {
        "channel_id": "UC_skincare_priya_in",
        "handle": "priyaglows",
        "title": "Priya Sharma | Indian Skincare",
        "url": "https://youtube.com/@priyaglows",
        "follower_count": 45000,
        "description": "Dermatologist-guided skincare for Indian skin tones. Reviewing sunscreen, barrier repair, and ayurvedic formulations. Collabs / PR: collab@priyaglows.invalid | IG: @priya.glows",
        "country": "India",
        "language": "English / Hindi",
        "recent_videos": [
            {
                "id": "vid_py_01",
                "title": "Top 5 Non-Greasy Sunscreens for Indian Summers (No White Cast)",
                "url": "https://youtube.com/watch?v=vid_py_01",
                "views": 52000,
                "likes": 2600,
                "comments": 240,
                "published_at": "2026-10-15T10:00:00Z",
            },
            {
                "id": "vid_py_02",
                "title": "How I Fixed My Damaged Skin Barrier in 14 Days | Ceramides & Centella",
                "url": "https://youtube.com/watch?v=vid_py_02",
                "views": 41000,
                "likes": 1950,
                "comments": 180,
                "published_at": "2026-10-28T12:00:00Z",
            },
            {
                "id": "vid_py_03",
                "title": "Bakuchiol vs Retinol: Natural Anti-Aging That Actually Works",
                "url": "https://youtube.com/watch?v=vid_py_03",
                "views": 38000,
                "likes": 1720,
                "comments": 150,
                "published_at": "2026-11-05T09:30:00Z",
            },
        ],
    },
    {
        "channel_id": "UC_ananya_cleanbeauty_in",
        "handle": "ananyacleanbeauty",
        "title": "Ananya Mukherjee - Clean Beauty India",
        "url": "https://youtube.com/@ananyacleanbeauty",
        "follower_count": 68000,
        "description": "Honest reviews of clean, vegan & organic Indian skincare startups. No sponsorships undisclosed! Business inquiries: partnerships@ananyamukherjee.invalid",
        "country": "India",
        "language": "Hindi",
        "recent_videos": [
            {
                "id": "vid_an_01",
                "title": "Testing 7 Viral Indian Skincare Serums: What Actually Worked?",
                "url": "https://youtube.com/watch?v=vid_an_01",
                "views": 84000,
                "likes": 3900,
                "comments": 380,
                "published_at": "2026-10-20T14:00:00Z",
            },
            {
                "id": "vid_an_02",
                "title": "Affordable Niacinamide & Zinc Serums That Cleared My Acne Marks",
                "url": "https://youtube.com/watch?v=vid_an_02",
                "views": 72000,
                "likes": 3200,
                "comments": 290,
                "published_at": "2026-11-02T11:00:00Z",
            },
        ],
    },
    {
        "channel_id": "UC_rohit_mensgrooming_in",
        "handle": "rohitgrooming",
        "title": "Rohit Verma | Men's Skincare & Grooming",
        "url": "https://youtube.com/@rohitgrooming",
        "follower_count": 28000,
        "description": "Minimalist skincare routines, beard care, and spf for Indian men. For business/collabs: rohit@vermagrooming.invalid",
        "country": "India",
        "language": "Hindi / English",
        "recent_videos": [
            {
                "id": "vid_rv_01",
                "title": "3-Step Daily Skincare Routine Every Indian Guy Needs",
                "url": "https://youtube.com/watch?v=vid_rv_01",
                "views": 31000,
                "likes": 1400,
                "comments": 120,
                "published_at": "2026-10-18T16:00:00Z",
            },
            {
                "id": "vid_rv_02",
                "title": "Best Moisturizers for Oily Skin in Humid Weather",
                "url": "https://youtube.com/watch?v=vid_rv_02",
                "views": 25000,
                "likes": 1100,
                "comments": 95,
                "published_at": "2026-11-08T13:00:00Z",
            },
        ],
    },
    {
        "channel_id": "UC_divya_dermat_in",
        "handle": "drdivyaskin",
        "title": "Dr. Divya Rao | Clinical Skincare",
        "url": "https://youtube.com/@drdivyaskin",
        "follower_count": 125000,  # Macro creator (above 100k bound)
        "description": "Consultant Dermatologist breaking down skincare science. Contact: clinic@drdivyarao.invalid",
        "country": "India",
        "language": "English",
        "recent_videos": [
            {
                "id": "vid_dr_01",
                "title": "Dermatologist Explains Chemical Sunscreens vs Physical Sunscreens",
                "url": "https://youtube.com/watch?v=vid_dr_01",
                "views": 140000,
                "likes": 6500,
                "comments": 520,
                "published_at": "2026-10-10T11:00:00Z",
            }
        ],
    },
    {
        "channel_id": "UC_simran_lifestyle_low_er",
        "handle": "simranlifestyle",
        "title": "Simran's Daily Vlogs & Beauty",
        "url": "https://youtube.com/@simranlifestyle",
        "follower_count": 55000,
        "description": "Daily family vlogs, shopping hauls, and random beauty. Collabs: simranvlogs@example.invalid",
        "country": "India",
        "language": "Hindi",
        "recent_videos": [
            {
                "id": "vid_sl_01",
                "title": "Huge Sarojini Nagar Winter Shopping Haul + Lipsticks",
                "url": "https://youtube.com/watch?v=vid_sl_01",
                "views": 90000,
                "likes": 400,  # Very low engagement: 400 / 90000 = ~0.44%
                "comments": 30,
                "published_at": "2026-10-12T15:00:00Z",
            }
        ],
    },
]


class YouTubeSearchAdapter:
    """Adapter for searching and retrieving YouTube creator intelligence."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        self.api_key = api_key or get_config().youtube_api_key or os.getenv("YOUTUBE_API_KEY", "")
        self.http_client = http_client
        self.last_discovery_meta: dict[str, Any] = {}

    async def search_creators(
        self,
        query: str,
        max_results: int = 10,
        region_code: Optional[str] = "IN",
        force_fixture: bool = False,
        api_key_override: Optional[str] = None,
        strict_live: bool = False,
        allow_high_quota: bool = False,
        queries: Optional[list[str]] = None,
        min_followers: Optional[int] = None,
        max_followers: Optional[int] = None,
        target_count: Optional[int] = None,
        seen_channel_ids: Optional[set[str] | list[str]] = None,
        page_requests: Optional[list[dict[str, str]]] = None,
    ) -> tuple[list[DiscoveredCreator], str]:
        """Searches YouTube for creators matching query niche.

        Uses video search (type=video) across expanded queries, batched channels.list prefilter,
        and per-survivor playlistItems + videos fetch. Keeps channel search only as labelled fallback.
        """
        effective_key = api_key_override or self.api_key
        if force_fixture:
            logger.info(f"Using labeled fixture dataset for query: '{query}'")
            fixtures = self._get_labeled_fixtures(max_results)
            self.last_discovery_meta = {
                "candidates_found": len(fixtures),
                "in_follower_range": len(fixtures),
                "examined_for_content": len(fixtures),
                "prefilter_counts": {"below_min_followers": 0, "above_max_followers": 0},
                "discovery_strategy": "fixture",
                "quota_units_used": 0,
            }
            return fixtures, "FIXTURE_DATA (Sample Skincare Creators)"

        if not effective_key:
            if strict_live:
                raise RuntimeError("YOUTUBE_API_KEY is missing for live YouTube discovery.")
            logger.info(f"No YOUTUBE_API_KEY configured; using labeled fixture dataset for query: '{query}'")
            fixtures = self._get_labeled_fixtures(max_results)
            self.last_discovery_meta = {
                "candidates_found": len(fixtures),
                "in_follower_range": len(fixtures),
                "examined_for_content": len(fixtures),
                "prefilter_counts": {"below_min_followers": 0, "above_max_followers": 0},
                "discovery_strategy": "fixture",
                "quota_units_used": 0,
            }
            return fixtures, "FIXTURE_DATA (Sample Skincare Creators)"

        active_queries = [q.strip() for q in (queries or [query]) if q and q.strip()] or [query]
        active_page_reqs = [pr for pr in (page_requests or []) if pr.get("query") and pr.get("page_token")]
        est = estimate_youtube_quota(
            max_creators=target_count or max_results,
            num_queries=len(active_queries) + len(active_page_reqs),
            expected_survivors=max((target_count or max_results) * 3, 10) if target_count else max_results,
        )
        if est["total_units"] > QUOTA_GUARD_LIMIT and not allow_high_quota:
            raise QuotaGuardError(
                f"Estimated YouTube API quota ({est['total_units']} units) exceeds QUOTA_GUARD_LIMIT "
                f"({QUOTA_GUARD_LIMIT}). Pass --allow-high-quota to proceed."
            )

        try:
            creators = await self._search_live_api(
                query,
                max_results,
                region_code,
                api_key=effective_key,
                queries=active_queries,
                min_followers=min_followers,
                max_followers=max_followers,
                target_count=target_count,
                seen_channel_ids=seen_channel_ids,
                page_requests=active_page_reqs,
            )
            strategy = self.last_discovery_meta.get("discovery_strategy", "video_search")
            if not creators:
                return [], f"LIVE_API (YouTube Data API v3 - 0 results, strategy={strategy})"
            if strategy == "channel_search_fallback":
                return creators, "LIVE_API (YouTube Data API v3 - channel search fallback after empty video search)"
            return creators, "LIVE_API (YouTube Data API v3)"
        except PartialLiveResultsError as partial_exc:
            safe_err = mask_secrets(partial_exc.message, extra_secrets=[effective_key])
            logger.warning(f"YouTube Live API partial failure ({safe_err}); returning {len(partial_exc.creators)} partial live results.")
            return partial_exc.creators, f"LIVE_API (partial - {safe_err})"
        except Exception as e:
            safe_err = mask_secrets(str(e), extra_secrets=[effective_key])
            if strict_live:
                raise RuntimeError(safe_err) from None
            logger.warning(f"YouTube Live API call failed ({safe_err}). Gracefully falling back to fixture data.")
            return self._get_labeled_fixtures(max_results), "FIXTURE_DATA (Sample Skincare Creators)"

    async def _search_live_api(
        self,
        query: str,
        max_results: int = 5,
        region_code: Optional[str] = "IN",
        api_key: Optional[str] = None,
        *,
        queries: Optional[list[str]] = None,
        min_followers: Optional[int] = None,
        max_followers: Optional[int] = None,
        target_count: Optional[int] = None,
        seen_channel_ids: Optional[set[str] | list[str]] = None,
        page_requests: Optional[list[dict[str, str]]] = None,
    ) -> list[DiscoveredCreator]:
        """Executes live YouTube Data API v3 discovery, size prefilter, and recent video retrieval."""
        effective_key = api_key or self.api_key
        partial_creators: list[DiscoveredCreator] = []
        active_queries = [q.strip() for q in (queries or [query]) if q and q.strip()] or [query]
        try:
            if self.http_client is not None:
                return await self._run_live_queries(
                    self.http_client,
                    active_queries,
                    max_results,
                    region_code,
                    effective_key,
                    partial_creators,
                    min_followers=min_followers,
                    max_followers=max_followers,
                    target_count=target_count,
                    seen_channel_ids=seen_channel_ids,
                    page_requests=page_requests,
                )
            async with httpx.AsyncClient(timeout=15.0) as client:
                return await self._run_live_queries(
                    client,
                    active_queries,
                    max_results,
                    region_code,
                    effective_key,
                    partial_creators,
                    min_followers=min_followers,
                    max_followers=max_followers,
                    target_count=target_count,
                    seen_channel_ids=seen_channel_ids,
                    page_requests=page_requests,
                )
        except PartialLiveResultsError:
            raise
        except httpx.TimeoutException as exc:
            msg = mask_secrets(f"YouTube API request timed out: {exc}", extra_secrets=[effective_key])
            if partial_creators:
                raise PartialLiveResultsError(partial_creators, msg) from None
            raise RuntimeError(msg) from None
        except httpx.HTTPError as exc:
            msg = mask_secrets(f"YouTube API HTTP error: {exc}", extra_secrets=[effective_key])
            if partial_creators:
                raise PartialLiveResultsError(partial_creators, msg) from None
            raise RuntimeError(msg) from None

    @staticmethod
    def _extract_yt_error(res: httpx.Response, effective_key: str) -> str:
        try:
            error_data = res.json().get("error", {})
        except Exception:
            error_data = {}
        reason = error_data.get("errors", [{}])[0].get("reason", "error")
        msg = error_data.get("message", "")
        return mask_secrets(
            f"YouTube API HTTP {res.status_code}: reason={reason} {msg}".strip(),
            extra_secrets=[effective_key],
        )

    async def _run_live_queries(
        self,
        client: httpx.AsyncClient,
        queries: list[str],
        max_results: int,
        region_code: Optional[str],
        effective_key: str,
        partial_creators: list[DiscoveredCreator],
        *,
        min_followers: Optional[int] = None,
        max_followers: Optional[int] = None,
        target_count: Optional[int] = None,
        seen_channel_ids: Optional[set[str] | list[str]] = None,
        page_requests: Optional[list[dict[str, str]]] = None,
    ) -> list[DiscoveredCreator]:
        """Execute type=video search (channel fallback only if empty), batched channels.list prefilter, and per-survivor video fetch."""
        search_url = f"{YOUTUBE_API_BASE_URL}/search"
        published_after = (
            datetime.now(timezone.utc) - timedelta(days=RECENT_WINDOW_DAYS)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

        prior_seen = set(seen_channel_ids or ())
        channel_hits: dict[str, int] = {}
        first_seen: list[str] = []
        query_yields: list[dict[str, Any]] = []
        quota_counts = {
            "search_list_calls": 0,
            "channels_list_calls": 0,
            "playlist_items_calls": 0,
            "videos_list_calls": 0,
        }

        async def _run_video_search_call(q_text: str, page_token: Optional[str] = None) -> None:
            new_for_q = 0
            search_params: dict[str, Any] = {
                "key": effective_key,
                "q": q_text,
                "type": "video",
                "part": "snippet",
                "maxResults": 50,
                "publishedAfter": published_after,
                "relevanceLanguage": DEFAULT_RELEVANCE_LANGUAGE,
            }
            if region_code:
                search_params["regionCode"] = region_code
            if page_token:
                search_params["pageToken"] = page_token

            res = await client.get(search_url, params=search_params)
            quota_counts["search_list_calls"] += 1
            if res.status_code in (400, 403):
                raise RuntimeError(self._extract_yt_error(res, effective_key))
            res.raise_for_status()
            payload = res.json()
            for item in payload.get("items", []):
                cid = (item.get("snippet") or {}).get("channelId") or (item.get("id") or {}).get("channelId")
                if not cid or cid in prior_seen:
                    continue
                if cid not in channel_hits:
                    channel_hits[cid] = 0
                    first_seen.append(cid)
                    new_for_q += 1
                channel_hits[cid] += 1
            query_yields.append(
                {
                    "query": q_text,
                    "new_unique_channels": new_for_q,
                    "next_page_token": payload.get("nextPageToken"),
                    "is_next_page": bool(page_token),
                }
            )

        # 1a. Optional nextPageToken pagination from highest-yield prior query
        for pr in (page_requests or []):
            q_txt = str(pr.get("query") or "").strip()
            pt_tok = str(pr.get("page_token") or "").strip()
            if q_txt and pt_tok:
                await _run_video_search_call(q_txt, page_token=pt_tok)

        # 1b. Primary discovery via type=video across active queries
        for q in queries:
            await _run_video_search_call(q)

        discovery_strategy = "video_search"

        # Labelled fallback only on initial round when video search returns nothing
        if not first_seen and not prior_seen and not page_requests:
            discovery_strategy = "channel_search_fallback"
            fb_params: dict[str, Any] = {
                "key": effective_key,
                "q": queries[0],
                "type": "channel",
                "part": "snippet",
                "maxResults": max(1, min(int(max_results), 50)),
            }
            if region_code:
                fb_params["regionCode"] = region_code
            fb_res = await client.get(search_url, params=fb_params)
            quota_counts["search_list_calls"] += 1
            if fb_res.status_code in (400, 403):
                raise RuntimeError(self._extract_yt_error(fb_res, effective_key))
            fb_res.raise_for_status()
            for item in fb_res.json().get("items", []):
                cid = (item.get("snippet") or {}).get("channelId") or (item.get("id") or {}).get("channelId")
                if not cid or cid in prior_seen:
                    continue
                if cid not in channel_hits:
                    channel_hits[cid] = 0
                    first_seen.append(cid)
                channel_hits[cid] += 1

        if not first_seen:
            quota_used = (
                quota_counts["search_list_calls"] * 100
                + quota_counts["channels_list_calls"]
                + quota_counts["playlist_items_calls"]
                + quota_counts["videos_list_calls"]
            )
            self.last_discovery_meta = {
                "candidates_found": 0,
                "in_follower_range": 0,
                "examined_for_content": 0,
                "prefilter_counts": {"below_min_followers": 0, "above_max_followers": 0},
                "discovery_strategy": discovery_strategy,
                "query_yields": query_yields,
                "quota_units_used": quota_used,
                "quota_call_counts": dict(quota_counts),
            }
            return []

        # Rank unique channel IDs by matching video count descending (tie-break: discovery order)
        order_index = {cid: idx for idx, cid in enumerate(first_seen)}
        ranked_channel_ids = sorted(
            first_seen, key=lambda cid: (-channel_hits[cid], order_index[cid])
        )

        # 2. Batched channels.list (up to 50 IDs per call, 1 unit each)
        channel_url = f"{YOUTUBE_API_BASE_URL}/channels"
        raw_channels: list[dict[str, Any]] = []
        seen_returned: set[str] = set()
        for start in range(0, len(ranked_channel_ids), 50):
            chunk = ranked_channel_ids[start : start + 50]
            c_res = await client.get(
                channel_url,
                params={
                    "key": effective_key,
                    "id": ",".join(chunk),
                    "part": "snippet,statistics,contentDetails",
                },
            )
            quota_counts["channels_list_calls"] += 1
            if c_res.status_code in (400, 403):
                raise RuntimeError(self._extract_yt_error(c_res, effective_key))
            c_res.raise_for_status()
            for c_item in c_res.json().get("items", []):
                c_id = c_item.get("id")
                if not c_id or c_id in seen_returned:
                    continue
                seen_returned.add(c_id)
                raw_channels.append(c_item)

        # Preserve ranked channel order even if channels.list returned items unsorted
        channel_by_id = {c["id"]: c for c in raw_channels}
        ordered_channels = [channel_by_id[cid] for cid in ranked_channel_ids if cid in channel_by_id]

        # 3. Size prefilter before spending per-channel playlistItems/videos quota
        prefilter_counts = {"below_min_followers": 0, "above_max_followers": 0}
        survivors: list[tuple[dict[str, Any], Optional[int]]] = []
        for c_item in ordered_channels:
            stats = c_item.get("statistics", {})
            hidden = bool(stats.get("hiddenSubscriberCount"))
            raw_subs = stats.get("subscriberCount")
            subscriber_count = None if (hidden or raw_subs is None) else int(raw_subs)

            if subscriber_count is not None:
                if min_followers is not None and subscriber_count < min_followers:
                    prefilter_counts["below_min_followers"] += 1
                    continue
                if max_followers is not None and subscriber_count > max_followers:
                    prefilter_counts["above_max_followers"] += 1
                    continue
            survivors.append((c_item, subscriber_count))

        survivor_cap = max(target_count * 3, 10) if target_count is not None else max_results
        examined_survivors = survivors[:survivor_cap]

        # 4. Fetch recent videos only for prefilter survivors
        for c_item, subscriber_count in examined_survivors:
            partial_creators.append(
                await self._fetch_channel_with_recent_videos(
                    client=client,
                    effective_key=effective_key,
                    c_item=c_item,
                    subscriber_count=subscriber_count,
                    partial_creators=partial_creators,
                    region_code=region_code,
                    quota_counts=quota_counts,
                )
            )

        quota_used = (
            quota_counts["search_list_calls"] * 100
            + quota_counts["channels_list_calls"]
            + quota_counts["playlist_items_calls"]
            + quota_counts["videos_list_calls"]
        )
        self.last_discovery_meta = {
            "candidates_found": len(ordered_channels),
            "in_follower_range": len(survivors),
            "examined_for_content": len(examined_survivors),
            "prefilter_counts": prefilter_counts,
            "discovery_strategy": discovery_strategy,
            "query_yields": query_yields,
            "quota_units_used": quota_used,
            "quota_call_counts": dict(quota_counts),
        }

        return partial_creators

    async def _fetch_channel_with_recent_videos(
        self,
        *,
        client: httpx.AsyncClient,
        effective_key: str,
        c_item: dict[str, Any],
        subscriber_count: Optional[int],
        partial_creators: list[DiscoveredCreator],
        region_code: Optional[str] = None,
        requested_handle: Optional[str] = None,
        quota_counts: Optional[dict[str, int]] = None,
    ) -> DiscoveredCreator:
        """Fetch uploads playlist items + batched video stats for one channel item."""
        c_id = c_item["id"]
        snippet = c_item.get("snippet", {})
        content_details = c_item.get("contentDetails", {})
        uploads_playlist_id = (content_details.get("relatedPlaylists") or {}).get("uploads")

        custom_url = snippet.get("customUrl", "")
        if requested_handle is not None:
            handle = requested_handle.lstrip("@")
        else:
            handle = custom_url.replace("@", "") if custom_url else c_id

        recent_samples: list[dict[str, Any]] = []
        if uploads_playlist_id:
            video_ids: list[str] = []
            pl_res = await client.get(
                f"{YOUTUBE_API_BASE_URL}/playlistItems",
                params={
                    "key": effective_key,
                    "part": "contentDetails,snippet",
                    "playlistId": uploads_playlist_id,
                    "maxResults": RECENT_VIDEO_COUNT,
                },
            )
            if quota_counts is not None:
                quota_counts["playlist_items_calls"] += 1
            if pl_res.status_code == 404:
                logger.warning(f"[YouTubeSearch] Uploads playlist {uploads_playlist_id} returned 404; keeping channel with 0 samples.")
            elif pl_res.status_code in (400, 403):
                err_msg = self._extract_yt_error(pl_res, effective_key)
                if partial_creators:
                    raise PartialLiveResultsError(partial_creators, err_msg)
                raise RuntimeError(err_msg)
            else:
                pl_res.raise_for_status()
                for pl_item in pl_res.json().get("items", []):
                    vid = (
                        (pl_item.get("contentDetails") or {}).get("videoId")
                        or ((pl_item.get("snippet") or {}).get("resourceId") or {}).get("videoId")
                    )
                    if vid and vid not in video_ids:
                        video_ids.append(vid)

            if video_ids:
                v_res = await client.get(
                    f"{YOUTUBE_API_BASE_URL}/videos",
                    params={
                        "key": effective_key,
                        "part": "snippet,statistics",
                        "id": ",".join(video_ids),
                    },
                )
                if quota_counts is not None:
                    quota_counts["videos_list_calls"] += 1
                if v_res.status_code in (400, 403):
                    err_msg = self._extract_yt_error(v_res, effective_key)
                    if partial_creators:
                        raise PartialLiveResultsError(partial_creators, err_msg)
                    raise RuntimeError(err_msg)
                v_res.raise_for_status()
                for v_item in v_res.json().get("items", []):
                    vid = v_item.get("id")
                    if not vid:
                        continue
                    v_snip = v_item.get("snippet", {})
                    v_stats = v_item.get("statistics", {})
                    views_raw = v_stats.get("viewCount")
                    likes_raw = v_stats.get("likeCount")
                    comments_raw = v_stats.get("commentCount")
                    recent_samples.append(
                        {
                            "id": vid,
                            "title": v_snip.get("title", ""),
                            "url": f"https://www.youtube.com/watch?v={vid}",
                            "description": v_snip.get("description", ""),
                            "views": int(views_raw) if views_raw is not None else None,
                            "likes": int(likes_raw) if likes_raw is not None else None,
                            "comments": int(comments_raw) if comments_raw is not None else None,
                            "published_at": v_snip.get("publishedAt"),
                        }
                    )

        return DiscoveredCreator(
            platform=Platform.YOUTUBE,
            platform_id=c_id,
            handle=handle,
            title=snippet.get("title", ""),
            url=f"https://youtube.com/{custom_url}" if custom_url else f"https://youtube.com/channel/{c_id}",
            follower_count=subscriber_count,
            description=snippet.get("description", ""),
            country=snippet.get("country", region_code),
            thumbnail_url=snippet.get("thumbnails", {}).get("default", {}).get("url"),
            recent_content_samples=recent_samples,
            source_url=f"{YOUTUBE_API_BASE_URL}/channels?id={c_id}",
            data_source="LIVE_API",
        )

    async def fetch_creators_by_handles(
        self,
        handles: list[str],
        api_key: Optional[str] = None,
        region_code: Optional[str] = "IN",
    ) -> dict[str, Any]:
        """Fetch live channel + up to RECENT_VIDEO_COUNT recent videos for exact YouTube handles."""
        effective_key = api_key or self.api_key
        if not effective_key:
            raise ValueError("Live YouTube API mode requires a valid YOUTUBE_API_KEY.")

        clean_handles = [h.strip() for h in handles if h and h.strip()]
        creators: list[DiscoveredCreator] = []
        statuses: dict[str, dict[str, str]] = {}
        partial = False
        fatal_error: Optional[str] = None

        async def _run_with_client(client: httpx.AsyncClient) -> None:
            nonlocal partial, fatal_error
            for raw_handle in clean_handles:
                try:
                    c_res = await client.get(
                        f"{YOUTUBE_API_BASE_URL}/channels",
                        params={
                            "key": effective_key,
                            "part": "snippet,statistics,contentDetails",
                            "forHandle": raw_handle,
                        },
                    )
                    if c_res.status_code == 404:
                        statuses[raw_handle] = {
                            "status": "skipped",
                            "reason": f"channel not found for handle '{raw_handle}' (HTTP 404)",
                        }
                        continue
                    if c_res.status_code == 400:
                        err_msg = self._extract_yt_error(c_res, effective_key)
                        statuses[raw_handle] = {
                            "status": "skipped",
                            "reason": f"forHandle unsupported or failed for '{raw_handle}': {err_msg}",
                        }
                        continue
                    if c_res.status_code in (403, 429) or c_res.status_code >= 500:
                        err_msg = self._extract_yt_error(c_res, effective_key)
                        statuses[raw_handle] = {"status": "skipped", "reason": err_msg}
                        fatal_error = err_msg
                        partial = len(creators) > 0
                        break
                    c_res.raise_for_status()
                    c_items = c_res.json().get("items") or []
                    if not c_items:
                        statuses[raw_handle] = {
                            "status": "skipped",
                            "reason": f"channel not found for handle '{raw_handle}'",
                        }
                        continue

                    c_item = c_items[0]
                    stats = c_item.get("statistics", {})
                    sub_hidden = bool(stats.get("hiddenSubscriberCount", False))
                    sub_raw = stats.get("subscriberCount")
                    subscriber_count = None if (sub_hidden or sub_raw is None) else int(sub_raw)

                    creator = await self._fetch_channel_with_recent_videos(
                        client=client,
                        effective_key=effective_key,
                        c_item=c_item,
                        subscriber_count=subscriber_count,
                        partial_creators=creators,
                        region_code=region_code,
                        requested_handle=raw_handle,
                    )
                    creators.append(creator)
                    statuses[raw_handle] = {
                        "status": "captured",
                        "reason": f"{len(creator.recent_content_samples)} recent video(s)",
                    }
                except PartialLiveResultsError as exc:
                    statuses[raw_handle] = {"status": "skipped", "reason": exc.error_message}
                    fatal_error = exc.error_message
                    partial = len(creators) > 0
                    break
                except (RuntimeError, httpx.HTTPError) as exc:
                    err_msg = mask_secrets(str(exc), extra_secrets=[effective_key])
                    statuses[raw_handle] = {"status": "skipped", "reason": err_msg}
                    fatal_error = err_msg
                    partial = len(creators) > 0
                    break

        if self.http_client is not None:
            await _run_with_client(self.http_client)
        else:
            async with httpx.AsyncClient(timeout=15.0) as client:
                await _run_with_client(client)

        return {
            "creators": creators,
            "statuses": statuses,
            "partial": partial,
            "error": fatal_error,
        }

    def _get_labeled_fixtures(self, max_results: int) -> list[DiscoveredCreator]:
        """Returns structured DiscoveredCreator models derived from the labeled fixture set."""
        results = []
        for raw in FIXTURE_YOUTUBE_CREATORS[:max_results]:
            results.append(
                DiscoveredCreator(
                    platform=Platform.YOUTUBE,
                    platform_id=raw["channel_id"],
                    handle=raw["handle"],
                    title=raw["title"],
                    url=raw["url"],
                    follower_count=raw["follower_count"],
                    description=raw["description"],
                    country=raw["country"],
                    language=raw["language"],
                    recent_content_samples=raw["recent_videos"],
                    source_url="FIXTURE_DATA (YouTube Skincare Sample Catalog)",
                    data_source="FIXTURE_DATA",
                )
            )
        return results
