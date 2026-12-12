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


def translate_line(text: str, src: str = "eng_Latn", dst: str = "mya_Mymr") -> str:
    clean = " ".join(re.sub(r"<[^>]+>", "", text).split()).strip()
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
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    out = res.stdout.strip()
    return out if out else clean


def convert_srt_text(srt_text: str, src: str = "eng_Latn", dst: str = "mya_Mymr") -> str:
    blocks = re.split(r"\r?\n\r?\n", srt_text.strip())
    output_blocks = []
    idx = 1

    for block in blocks:
        lines = [ln.strip("\r") for ln in block.splitlines() if ln.strip() != ""]
        if len(lines) < 2:
            continue

        # line 0 = index, line 1 = timestamp (or line 0 = timestamp if index omitted)
        if "-->" in lines[0]:
            ts = lines[0]
            dialogue = " ".join(lines[1:])
        elif len(lines) >= 3 and "-->" in lines[1]:
            ts = lines[1]
            dialogue = " ".join(lines[2:])
        else:
            continue

        translated = translate_line(dialogue, src=src, dst=dst)
        output_blocks.append(f"{idx}\n{ts}\n{translated}")
        idx += 1

    return "\n\n".join(output_blocks) + "\n"


@app.get("/translate-srt", response_class=PlainTextResponse)
async def translate_srt(
    srt_url: str = Query(...),
    src: str = Query("eng_Latn"),
    dst: str = Query("mya_Mymr"),
):
    key = hashlib.sha256(f"{src}:{dst}:{srt_url}".encode()).hexdigest()
    cache_file = os.path.join(CACHE_DIR, f"{key}.srt")

    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        resp = await client.get(srt_url)
        resp.raise_for_status()
        raw_srt = resp.text

    translated_srt = convert_srt_text(raw_srt, src=src, dst=dst)

    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(translated_srt)

    return translated_srt
