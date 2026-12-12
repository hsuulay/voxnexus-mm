from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import re
import subprocess
import httpx
from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse

app = FastAPI()

CLI_PATH = "/app/voxnexus-mt.cpp/build/bin/voxnexus-mt-cli"
MODEL_PATH = "/app/model/VoxNexus-MT-0.6B-Q4_0.gguf"
CACHE_DIR = "/app/cache"
os.makedirs(CACHE_DIR, exist_ok=True)

TS_RE = re.compile(
    r"((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)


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


def translate_line(text: str, src: str = "eng_Latn", dst: str = "mya_Mymr") -> str:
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
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    out = res.stdout.strip()
    return out if out else clean


def parse_cues(content: str) -> list[tuple[str, str]]:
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
        if dialogue:
            cues.append((ts_match, dialogue))

    return cues


def convert_subtitle_to_srt(
    content: str,
    src: str = "eng_Latn",
    dst: str = "mya_Mymr",
    limit: int | None = None,
) -> str:
    cues = parse_cues(content)
    if limit is not None and limit > 0:
        cues = cues[:limit]
    if not cues:
        return ""

    dialogues = [d for _, d in cues]
    with ThreadPoolExecutor(max_workers=2) as pool:
        translated_list = list(pool.map(lambda d: translate_line(d, src=src, dst=dst), dialogues))

    out_blocks: list[str] = []
    for idx, ((ts, _), translated) in enumerate(zip(cues, translated_list), start=1):
        out_blocks.append(f"{idx}\n{ts}\n{translated}")

    return "\n\n".join(out_blocks) + "\n"


@app.get("/translate-sub", response_class=PlainTextResponse)
async def translate_sub(
    sub_url: str = Query(...),
    src: str = Query("eng_Latn"),
    dst: str = Query("mya_Mymr"),
    limit: int | None = Query(None),
):
    cache_key_raw = f"{src}:{dst}:{sub_url}:limit={limit}"
    key = hashlib.sha256(cache_key_raw.encode()).hexdigest()
    cache_file = os.path.join(CACHE_DIR, f"{key}.srt")

    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        resp = await client.get(sub_url)
        resp.raise_for_status()
        raw_sub = resp.text

    translated_srt = convert_subtitle_to_srt(raw_sub, src=src, dst=dst, limit=limit)

    if translated_srt.strip():
        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(translated_srt)

    return translated_srt
