from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import re
import subprocess
import threading
import time
import uuid
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse

app = FastAPI(title="VoxNexus Subtitle Translator API")

CLI_PATH = os.getenv("CLI_PATH", "/app/voxnexus-mt.cpp/build/bin/voxnexus-mt-cli")
MODEL_PATH = os.getenv("MODEL_PATH", "/app/model/VoxNexus-MT-0.6B-Q4_0.gguf")
CACHE_DIR = os.getenv("CACHE_DIR", "/app/cache")
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "2"))

os.makedirs(CACHE_DIR, exist_ok=True)

TS_RE = re.compile(
    r"((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)
CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


@app.get("/health")
def health():
    return {
        "ok": True,
        "cli_exists": os.path.exists(CLI_PATH),
        "model_exists": os.path.exists(MODEL_PATH),
        "cache_dir": CACHE_DIR,
    }


def to_srt_time(ts: str) -> str:
    t = ts.strip().replace(".", ",")
    parts = t.split(":")
    if len(parts) == 2:
        return f"00:{parts[0].zfill(2)}:{parts[1]}"
    if len(parts) == 3:
        return f"{parts[0].zfill(2)}:{parts[1]}:{parts[2]}"
    return t


def clean_cue_text(lines: list[str]) -> str:
    joined = " ".join(lines)
    joined = re.sub(r"<[^>]+>", "", joined)
    return " ".join(joined.split()).strip()


def should_keep_dialogue(dialogue: str, only_lang: str | None) -> bool:
    if not dialogue:
        return False
    if only_lang == "chinese":
        return bool(CJK_RE.search(dialogue))
    if only_lang == "english":
        return not bool(CJK_RE.search(dialogue))
    return True


def parse_cues(content: str, only_lang: str | None = None) -> list[tuple[str, str]]:
    text = content.lstrip("\ufeff").strip()
    if text.startswith("WEBVTT"):
        text = re.sub(r"^WEBVTT[^\n]*\n?", "", text, count=1)

    blocks = re.split(r"\r?\n\r?\n", text.strip())
    cues: list[tuple[str, str]] = []

    for block in blocks:
        lines = [ln.strip("\r") for ln in block.splitlines() if ln.strip() != ""]
        if not lines or lines[0].startswith(("NOTE", "STYLE")):
            continue

        ts_match = None
        dialogue_lines: list[str] = []

        for i, ln in enumerate(lines[:3]):
            m = TS_RE.search(ln)
            if m:
                start_srt = to_srt_time(m.group(1))
                end_srt = to_srt_time(m.group(2))
                ts_match = f"{start_srt} --> {end_srt}"
                dialogue_lines = lines[i + 1 :]
                break

        if not ts_match or not dialogue_lines:
            continue

        dialogue = clean_cue_text(dialogue_lines)
        if should_keep_dialogue(dialogue, only_lang=only_lang):
            cues.append((ts_match, dialogue))

    return cues


def translate_line(text: str, src: str = "zho_Hans", dst: str = "mya_Mymr") -> str:
    clean = clean_cue_text([text])
    if not clean:
        return ""

    cmd = [
        CLI_PATH,
        "--model", MODEL_PATH,
        "--source", src,
        "--target", dst,
        "--repetition-penalty", "1.0",
        "--text", clean,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        out = (res.stdout or "").strip()
        return out if out else clean
    except Exception:
        return clean


def fetch_subtitle_text(sub_url: str) -> str:
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(sub_url)
            resp.raise_for_status()
            return resp.text
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=502,
            detail=f"Subtitle server returned HTTP {e.response.status_code} for {sub_url}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch subtitle URL ({sub_url}): {e}",
        )


def build_cache_path(
    sub_url: str,
    src: str,
    dst: str,
    limit: int | None,
    only_lang: str | None,
) -> str:
    raw_key = f"{src}:{dst}:{sub_url}:limit={limit}:lang={only_lang}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{digest}.srt")


def convert_cues_to_srt(
    cues: list[tuple[str, str]],
    src: str,
    dst: str,
    progress_cb=None,
) -> str:
    if not cues:
        return ""

    total = len(cues)
    completed = 0
    lock = threading.Lock()

    def worker(item: tuple[int, tuple[str, str]]) -> tuple[int, str, str]:
        nonlocal completed
        idx, (ts, dialogue) = item
        translated = translate_line(dialogue, src=src, dst=dst)
        with lock:
            completed += 1
            if progress_cb:
                progress_cb(completed, total)
        return idx, ts, translated

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        results = list(pool.map(worker, enumerate(cues, start=1)))

    results.sort(key=lambda x: x[0])
    out_blocks = [f"{idx}\n{ts}\n{translated}" for idx, ts, translated in results]
    return "\n\n".join(out_blocks) + "\n"


@app.get("/translate-sub", response_class=PlainTextResponse)
def translate_sub(
    sub_url: str = Query(...),
    src: str = Query("zho_Hans"),
    dst: str = Query("mya_Mymr"),
    limit: int | None = Query(None, ge=1),
    only_lang: str | None = Query(None, pattern="^(chinese|english)$"),
    nocache: int = Query(0),
):
    cache_file = build_cache_path(sub_url, src, dst, limit, only_lang)
    if not nocache and os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()

    raw_sub = fetch_subtitle_text(sub_url)
    cues = parse_cues(raw_sub, only_lang=only_lang)
    if limit is not None:
        cues = cues[:limit]

    srt_output = convert_cues_to_srt(cues, src=src, dst=dst)
    if srt_output.strip():
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(srt_output)

    return srt_output


def _run_job(
    job_id: str,
    sub_url: str,
    src: str,
    dst: str,
    limit: int | None,
    only_lang: str | None,
    nocache: bool,
):
    try:
        cache_file = build_cache_path(sub_url, src, dst, limit, only_lang)
        if not nocache and os.path.exists(cache_file):
            with JOBS_LOCK:
                JOBS[job_id].update({
                    "status": "completed",
                    "progress": 100,
                    "srt_path": cache_file,
                })
            return

        raw_sub = fetch_subtitle_text(sub_url)
        cues = parse_cues(raw_sub, only_lang=only_lang)
        if limit is not None:
            cues = cues[:limit]

        with JOBS_LOCK:
            JOBS[job_id]["total_cues"] = len(cues)

        def on_progress(done: int, total: int):
            pct = int((done / max(total, 1)) * 100)
            with JOBS_LOCK:
                JOBS[job_id]["done_cues"] = done
                JOBS[job_id]["progress"] = pct

        srt_output = convert_cues_to_srt(cues, src=src, dst=dst, progress_cb=on_progress)
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(srt_output)

        with JOBS_LOCK:
            JOBS[job_id].update({
                "status": "completed",
                "progress": 100,
                "srt_path": cache_file,
                "finished_at": time.time(),
            })
    except HTTPException as e:
        with JOBS_LOCK:
            JOBS[job_id].update({"status": "failed", "error": e.detail})
    except Exception as e:
        with JOBS_LOCK:
            JOBS[job_id].update({"status": "failed", "error": str(e)})


@app.post("/jobs")
def create_job(
    sub_url: str = Query(...),
    src: str = Query("zho_Hans"),
    dst: str = Query("mya_Mymr"),
    limit: int | None = Query(None, ge=1),
    only_lang: str | None = Query(None, pattern="^(chinese|english)$"),
    nocache: int = Query(0),
):
    job_id = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress": 0,
            "done_cues": 0,
            "total_cues": 0,
            "created_at": time.time(),
            "srt_path": None,
            "error": None,
        }

    t = threading.Thread(
        target=_run_job,
        args=(job_id, sub_url, src, dst, limit, only_lang, bool(nocache)),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}", "sub_url": f"/jobs/{job_id}/sub.srt"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(job)


@app.get("/jobs/{job_id}/sub.srt", response_class=PlainTextResponse)
def download_job_sub(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed" or not job.get("srt_path"):
        raise HTTPException(status_code=409, detail=f"Job status is {job['status']}")
    with open(job["srt_path"], "r", encoding="utf-8") as f:
        return f.read()
