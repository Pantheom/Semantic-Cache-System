import os
import re
import threading
import requests
import math
from typing import Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from supabase import create_client, Client

load_dotenv()

app = FastAPI(title="Hybrid Semantic Cache API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Config & Initialization ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "your-supabase-url")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "your-supabase-anon-key")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- Device Detection ---
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print(f"[DEVICE] GPU detected: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda}) — Loading model on GPU")
else:
    print("[DEVICE] No GPU detected — Loading model on CPU")

print(f"Loading Embedding Model on {device.upper()}...")
embedding_model = SentenceTransformer('all-mpnet-base-v2', device=device)

print("Loading Cross-Encoder Reranker on CPU (saving GPU VRAM)...")
reranker_model = CrossEncoder('BAAI/bge-reranker-base', device='cpu')

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
RERANKER_THRESHOLD   = float(os.getenv("RERANKER_THRESHOLD", "0.70"))

# Classifier service — runs separately on port 8001
CLASSIFIER_URL           = os.getenv("CLASSIFIER_URL", "http://127.0.0.1:8001/classify")
CLASSIFIER_HEURISTIC_URL = os.getenv(
    "CLASSIFIER_HEURISTIC_URL",
    CLASSIFIER_URL.rstrip("/") + "/heuristic" if CLASSIFIER_URL.rstrip("/").endswith("/classify") else "http://127.0.0.1:8001/classify/heuristic",
)
CLASSIFIER_TIMEOUT           = 5     # seconds (full NLI)
CLASSIFIER_HEURISTIC_TIMEOUT = 1.5   # seconds (fast 0-1ms heuristic pre-check)
STORE_PRIVACY_GUARD          = os.getenv("STORE_PRIVACY_GUARD", "true").strip().lower() in ("1", "true", "yes")

# EC2 Free-Tier-Safe L1 RAM Cache limits (clear-and-repopulate when near limit)
RAM_CACHE_MAX_ENTRIES   = int(os.getenv("RAM_CACHE_MAX_ENTRIES", "2000"))
RAM_CACHE_MAX_MB        = float(os.getenv("RAM_CACHE_MAX_MB", "16.0"))
RAM_CLEAR_THRESHOLD_PCT = float(os.getenv("RAM_CLEAR_THRESHOLD_PCT", "0.90"))
RAM_MIN_FREE_MB         = float(os.getenv("RAM_MIN_FREE_MB", "150.0"))

_WS_RE = re.compile(r"\s+")


def _normalize_prompt_key(prompt: str) -> str:
    return _WS_RE.sub(" ", (prompt or "").strip().lower())


def _get_host_available_mb() -> Optional[float]:
    """Read Linux MemAvailable from /proc/meminfo without external dependencies."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
    except Exception:
        return None
    return None


class EC2SafeRamCache:
    """
    Thread-safe L1 in-memory exact/normalized cache sized for AWS EC2 free tier.
    When entry count, byte ceiling, or host available RAM approaches capacity,
    clears the entire RAM cache cleanly to reclaim memory and repopulates
    organically from subsequent DB hits and /store writes.
    """

    def __init__(
        self,
        max_entries: int = RAM_CACHE_MAX_ENTRIES,
        max_mb: float = RAM_CACHE_MAX_MB,
        clear_threshold_pct: float = RAM_CLEAR_THRESHOLD_PCT,
        min_free_mb: float = RAM_MIN_FREE_MB,
    ) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, dict] = {}
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(1024, int(max_mb * 1024 * 1024))
        self._clear_threshold_pct = min(max(float(clear_threshold_pct), 0.1), 1.0)
        self._min_free_mb = max(0.0, float(min_free_mb))
        self._current_bytes = 0
        self._clear_count = 0

    def get(self, prompt: str) -> Optional[dict]:
        key = _normalize_prompt_key(prompt)
        if not key:
            return None
        with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                entry["hits"] = entry.get("hits", 0) + 1
                return dict(entry)
        return None

    def _is_near_limit(self, incoming_bytes: int) -> Optional[str]:
        if len(self._store) >= self._max_entries:
            return f"entry_limit ({len(self._store)}/{self._max_entries})"
        if (self._current_bytes + incoming_bytes) >= int(self._max_bytes * self._clear_threshold_pct):
            return f"byte_limit ({self._current_bytes / (1024*1024):.2f}MB / {self._max_bytes / (1024*1024):.2f}MB)"
        if self._min_free_mb > 0:
            avail_mb = _get_host_available_mb()
            if avail_mb is not None and avail_mb < self._min_free_mb:
                return f"low_host_ram ({avail_mb:.1f}MB < {self._min_free_mb:.1f}MB)"
        return None

    def put(self, prompt: str, response: str, row_id: Optional[str] = None) -> None:
        key = _normalize_prompt_key(prompt)
        if not key or not response:
            return
        entry_bytes = len(key.encode("utf-8")) + len(response.encode("utf-8")) + 128
        with self._lock:
            if key in self._store:
                old_bytes = int(self._store[key].get("bytes", 0))
                self._current_bytes = max(0, self._current_bytes - old_bytes)
            else:
                reason = self._is_near_limit(entry_bytes)
                if reason:
                    cleared_n = len(self._store)
                    self._store.clear()
                    self._current_bytes = 0
                    self._clear_count += 1
                    print(f"[RAM CLEAR] Cleared {cleared_n} L1 RAM entries due to {reason} (clear #{self._clear_count}); repopulating.")

            self._store[key] = {
                "prompt": prompt.strip(),
                "response": response.strip(),
                "row_id": row_id,
                "bytes": entry_bytes,
                "hits": 0,
            }
            self._current_bytes += entry_bytes

    def clear(self) -> int:
        with self._lock:
            n = len(self._store)
            self._store.clear()
            self._current_bytes = 0
            self._clear_count += 1
            return n

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._store),
                "max_entries": self._max_entries,
                "used_mb": round(self._current_bytes / (1024 * 1024), 4),
                "max_mb": round(self._max_bytes / (1024 * 1024), 2),
                "clear_count": self._clear_count,
                "host_available_mb": _get_host_available_mb(),
            }


ram_cache = EC2SafeRamCache()

class QueryRequest(BaseModel):
    prompt: str

class StoreRequest(BaseModel):
    prompt:   str = Field(..., min_length=1, description="The user prompt to store.")
    response: str = Field(..., min_length=1, description="The LLM response to cache.")

# --- Helpers ---

def record_hit(row_id: str):
    """
    Background task — atomically increments hit_count and refreshes
    last_accessed_at for the matched DB row via the increment_hit() RPC.

    row_id is a UUID string (Supabase returns uuid columns as str in Python).
    Called via FastAPI BackgroundTasks so it never blocks the response.
    A failure here is logged but does not affect the user-facing result.
    """
    try:
        supabase.rpc("increment_hit", {"p_row_id": str(row_id)}).execute()
        print(f"[HIT TRACK] Row {row_id} hit_count incremented.")
    except Exception as e:
        print(f"[HIT TRACK] Failed to increment hit for row {row_id}: {e}")

def classify_query(query: str) -> dict:
    """
    Calls the classifier service (port 8001) to decide PERSONAL vs GENERAL.

    Called on every request — on hits to inform the calling backend of query type,
    on misses so the calling backend knows whether this query is safe to cache
    (GENERAL = cacheable, PERSONAL = skip storage).

    Defaults to PERSONAL if the classifier is unreachable:
    better to skip caching than to risk storing private data.

    Returns a dict:
      { "label": "GENERAL" | "PERSONAL",
        "decision_layer": "HEURISTIC" | "NLI" | "UNAVAILABLE",
        "heuristic_reason": str | None }
    """
    try:
        resp   = requests.post(CLASSIFIER_URL, json={"query": query}, timeout=CLASSIFIER_TIMEOUT)
        result = resp.json()
        label  = result.get("final_label", "PERSONAL")
        layer  = result.get("decision_layer", "?")
        reason = result.get("heuristic_reason")
        print(f"[CLASSIFIER] '{query[:45]}' -> {label} (layer: {layer}" +
              (f", reason: {reason}" if reason else "") + ")")
        return {"label": label, "decision_layer": layer, "heuristic_reason": reason}
    except Exception as e:
        print(f"[CLASSIFIER] Unreachable: {e} — defaulting to PERSONAL")
        return {"label": "PERSONAL", "decision_layer": "UNAVAILABLE", "heuristic_reason": None}

def check_heuristic_privacy(query: str) -> dict:
    """
    Fast ~1 ms heuristic pre-check via :8001/classify/heuristic.
    Used BEFORE L1/L2 cache lookup (preventing read-path PII leaks) and inside
    /store (preventing accidental storage of PERSONAL queries).
    If :8001 is unreachable, fails open on read pre-check (falling through to
    full classify_query on miss) and logs a warning.
    """
    try:
        resp = requests.post(
            CLASSIFIER_HEURISTIC_URL,
            json={"query": query},
            timeout=CLASSIFIER_HEURISTIC_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            return {
                "label": str(data.get("label", "GENERAL")).upper(),
                "reason": data.get("reason"),
                "reachable": True,
            }
    except Exception as e:
        print(f"[HEURISTIC PRE-CHECK] Unreachable ({e})")
    return {"label": "GENERAL", "reason": None, "reachable": False}


# --- Health Check Endpoint ---
@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "cache_api",
        "device": device,
        "ram_cache": ram_cache.stats(),
    }


# --- Cache Store Endpoint ---
@app.post("/store")
async def store_entry(request: StoreRequest):
    """
    Compute embedding for the prompt and insert into shared_llm_cache,
    and warm the EC2-safe L1 RAM cache.
    Enforces the 1 ms heuristic privacy guard so PERSONAL queries are never
    stored in RAM or Supabase.
    """
    prompt_text   = request.prompt.strip()
    response_text = request.response.strip()

    if STORE_PRIVACY_GUARD:
        h_check = check_heuristic_privacy(prompt_text)
        if h_check["label"] == "PERSONAL":
            print(f"[STORE BLOCKED] Refusing to store PERSONAL prompt '{prompt_text[:50]}' (reason: {h_check['reason']})")
            return {"status": "skipped_personal", "id": None}

    # Compute embedding using the already-loaded model
    embedding = embedding_model.encode(prompt_text).tolist()

    result = supabase.table("shared_llm_cache").insert({
        "query_text":    prompt_text,
        "response_text": response_text,
        "embedding":     embedding,
    }).execute()

    row_id = result.data[0]["id"] if result.data else None
    ram_cache.put(prompt_text, response_text, row_id=row_id)
    print(f"[STORE] Inserted row id={row_id} query='{prompt_text[:50]}'")
    return {"status": "ok", "id": row_id}

# --- Core Query Endpoint ---
@app.post("/query")
async def process_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Two-tier cache lookup (L1 EC2-safe RAM -> L2 Supabase pgvector + reranker)
    guarded by a fast ~1 ms heuristic privacy pre-check so PII queries never
    leak cached answers.
    """
    user_prompt = request.prompt.strip()

    # 0. Fast ~1 ms heuristic privacy pre-check BEFORE cache lookup
    h_pre = check_heuristic_privacy(user_prompt)
    if h_pre["label"] == "PERSONAL":
        print(f"[PRIVACY BYPASS] '{user_prompt[:50]}' blocked before cache lookup (reason: {h_pre['reason']})")
        return {
            "status":          "success",
            "source":          "Cache_Miss",
            "response":        None,
            "classification":  "PERSONAL",
            "debug": {
                "tier":               "MISS",
                "cached":             False,
                "classifier_called":  True,
                "decision_layer":     "HEURISTIC_PRECHECK",
                "heuristic_reason":   h_pre["reason"],
            },
        }

    # 1. Tier 0: L1 EC2-Safe RAM Exact/Normalized Match (< 2 ms)
    ram_hit = ram_cache.get(user_prompt)
    if ram_hit is not None:
        if ram_hit.get("row_id"):
            background_tasks.add_task(record_hit, ram_hit["row_id"])
        print(f"[RAM HIT]  '{user_prompt[:50]}' (ram_hits: {ram_hit.get('hits', 1)})")
        return {
            "status":          "success",
            "source":          "RAM_Exact_Hit",
            "response":        ram_hit["response"],
            "classification":  "GENERAL",
            "debug": {
                "tier":               "RAM",
                "cached":             True,
                "similarity_score":   1.0,
                "reranker_score":     1.0,
                "hit_count":          ram_hit.get("hits", 1),
                "classifier_called":  True,
                "classifier_note":    "Passed heuristic pre-check; served from EC2-safe L1 RAM cache",
            },
        }

    # 2. Embed the query for L2 Semantic DB Match
    query_vector = embedding_model.encode(user_prompt).tolist()

    # 3. Tier 1: Semantic DB Match
    try:
        db_search = supabase.rpc(
            "match_shared_cache",
            {
                "query_embedding": query_vector,
                "match_threshold": SIMILARITY_THRESHOLD,
                "match_count":     1
            }
        ).execute()

        if db_search.data:
            matched_row     = db_search.data[0]
            matched_id      = matched_row["id"]
            matched_query   = matched_row["query_text"]
            cached_response = matched_row["response_text"]
            similarity      = round(matched_row["similarity"], 4)
            current_hits    = matched_row.get("hit_count", 0)

            # Tier 1b: Cross-Encoder Reranker Verification
            raw_logit      = reranker_model.predict([user_prompt, matched_query])
            reranker_score = round(1 / (1 + math.exp(-float(raw_logit))), 4)

            if reranker_score >= RERANKER_THRESHOLD:
                print(f"[DB HIT]   '{user_prompt[:50]}' (similarity: {similarity}, reranker: {reranker_score}, hits: {current_hits})")

                # Warm L1 RAM cache for instant future repeats + increment DB hit count
                ram_cache.put(user_prompt, cached_response, row_id=matched_id)
                background_tasks.add_task(record_hit, matched_id)

                return {
                    "status":          "success",
                    "source":          "DB_Semantic_Hit",
                    "response":        cached_response,
                    "classification":  "GENERAL",
                    "debug": {
                        "tier":               "DB",
                        "cached":             True,
                        "similarity_score":   similarity,
                        "reranker_score":     reranker_score,
                        "reranker_model":     "BAAI/bge-reranker-base",
                        "hit_count":          current_hits + 1,
                        "classifier_called":  True,
                        "classifier_note":    "Passed heuristic pre-check; DB entries are GENERAL",
                    }
                }
            else:
                print(f"[CACHE REJECT] '{user_prompt[:45]}' matched DB '{matched_query[:45]}' "
                      f"(similarity: {similarity}) but rejected by reranker ({reranker_score} < {RERANKER_THRESHOLD})")
    except Exception as e:
        print(f"Vector/Reranker search failed: {e}")

    # 4. Cache Miss -- run full classifier (Heuristic + tuned DeBERTa NLI)
    classification = classify_query(user_prompt)
    query_type     = classification["label"]
    print(f"[MISS]     '{user_prompt[:50]}' -- classification: {query_type}")

    return {
        "status":          "success",
        "source":          "Cache_Miss",
        "response":        None,
        "classification":  query_type,
        "debug": {
            "tier":               "MISS",
            "cached":             False,
            "classifier_called":  True,
            "decision_layer":     classification["decision_layer"],
            "heuristic_reason":   classification["heuristic_reason"],
        }
    }
