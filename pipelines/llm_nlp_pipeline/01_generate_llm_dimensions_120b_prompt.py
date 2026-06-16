# -*- coding: utf-8 -*-
"""Generate multi-dimensional LLM features from mentor feedback.

The script is resumable and writes one row per student after every chunk.
It uses one model and one stable rubric for both train and test.

Examples:
    python 01_generate_llm_dimensions.py --split train --limit 300
    python 01_generate_llm_dimensions.py --split both
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).resolve().parent / "cache"
URL = "http://localhost:11434/api/chat"
ID = "student_id"
TEXT = "mentor_feedback_text"
FIELDS = [
    "overall_potential",
    "technical_depth",
    "growth_potential",
    "red_flag_risk",
    "communication",
    "problem_solving",
]
OUTPUT_FIELDS = [f"llm_{field}" for field in FIELDS]

SYSTEM_PROMPT = """
Sen deneyimli bir teknik ise alim ve kariyer degerlendirme uzmanisin.
Verilen mentor geri bildirimini SADECE metindeki kanita dayanarak degerlendir.
Tam olarak su JSON nesnesini dondur; baska yazi yazma:
{"overall_potential":0,"technical_depth":0,"growth_potential":0,
"red_flag_risk":0,"communication":0,"problem_solving":0}

Her deger 0-100 arasinda bir tam sayi olmali.
- overall_potential: genel kariyer basarisi potansiyeli
- technical_depth: teknik bilgi ve uygulama derinligi
- growth_potential: gelisime aciklik, ogrenme ve ilerleme sinyali
- red_flag_risk: ciddi eksik veya risk; 100=cok yuksek risk, 0=risk yok
- communication: iletisim, takim calismasi ve profesyonel ifade
- problem_solving: analitik dusunme ve problem cozme

Ortalama bir aday genelde 70-75 civarindadir. Alanlari ayni puanlama;
metindeki guclu ve zayif yonleri boyutlara ayir.
""".strip()


def model_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def parse_payload(content: str) -> dict[str, int] | None:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    result: dict[str, int] = {}
    for field in FIELDS:
        value = payload.get(field)
        if isinstance(value, bool):
            return None
        try:
            value = int(round(float(value)))
        except (TypeError, ValueError):
            return None
        result[f"llm_{field}"] = int(np.clip(value, 0, 100))
    return result


def call_model(text: str, model: str, timeout: int) -> tuple[dict[str, int] | None, str]:
    try:
        response = requests.post(
            URL,
            json={
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": str(text)[:1600]},
                ],
            },
            timeout=timeout,
        )
        if response.status_code == 429:
            return None, "rate"
        if response.status_code != 200:
            return None, f"http_{response.status_code}"
        content = response.json().get("message", {}).get("content", "")
        parsed = parse_payload(content)
        return (parsed, "ok") if parsed is not None else (None, "parse")
    except requests.RequestException:
        return None, "request"
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, "response"


def load_cache(path: Path) -> dict[str, dict[str, int]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if not set([ID, *OUTPUT_FIELDS]).issubset(frame.columns):
        raise ValueError(f"Unexpected cache schema: {path}")
    complete = frame[OUTPUT_FIELDS].notna().all(axis=1)
    return {
        str(row[ID]): {field: int(row[field]) for field in OUTPUT_FIELDS}
        for _, row in frame.loc[complete].iterrows()
    }


def flush_cache(path: Path, source_ids: pd.Series, scored: dict[str, dict[str, int]]) -> None:
    rows = []
    for student_id in source_ids.astype(str):
        values = scored.get(student_id)
        if values is not None:
            rows.append({ID: student_id, **values})
    pd.DataFrame(rows, columns=[ID, *OUTPUT_FIELDS]).to_csv(path, index=False)


def wait_for_quota(model: str, timeout: int, probe_sleep: int) -> None:
    while True:
        _, status = call_model("Teknik yetkinligi guclu, iletisimi orta.", model, timeout)
        if status == "ok":
            print("quota available; resuming", flush=True)
            return
        print(f"quota unavailable ({status}); sleeping {probe_sleep}s", flush=True)
        time.sleep(probe_sleep)


def choose_ids(df: pd.DataFrame, scored: dict[str, dict[str, int]], limit: int, seed: int) -> list[str]:
    remaining = [sid for sid in df[ID].astype(str) if sid not in scored]
    if limit <= 0 or limit >= len(remaining):
        return remaining
    rng = np.random.RandomState(seed)
    return list(rng.choice(remaining, size=limit, replace=False))


def run_split(df: pd.DataFrame, tag: str, args: argparse.Namespace) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"llm_dimensions_{model_slug(args.model)}_{tag}.csv"
    scored = load_cache(path)
    selected = set(choose_ids(df, scored, args.limit, args.sample_seed))
    source = {
        str(row[ID]): row[TEXT]
        for _, row in df.loc[df[ID].astype(str).isin(selected), [ID, TEXT]].iterrows()
    }
    todo = list(source)
    lock = threading.Lock()
    print(f"[{tag}] cached={len(scored)} selected_todo={len(todo)} output={path}", flush=True)

    while todo:
        chunk_ids = todo[: args.chunk]
        statuses: dict[str, int] = {}

        def worker(student_id: str) -> None:
            value, status = call_model(source[student_id], args.model, args.timeout)
            with lock:
                statuses[status] = statuses.get(status, 0) + 1
                if value is not None:
                    scored[student_id] = value

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(worker, chunk_ids))
        flush_cache(path, df[ID], scored)
        todo = [student_id for student_id in todo if student_id not in scored]
        print(
            f"[{tag}] total_scored={len(scored)}/{len(df)} remaining_selected={len(todo)} "
            f"statuses={statuses}",
            flush=True,
        )
        rate_count = statuses.get("rate", 0)
        if rate_count > max(1, len(chunk_ids) // 4):
            wait_for_quota(args.model, args.timeout, args.probe_sleep)
        elif todo and sum(v for k, v in statuses.items() if k != "ok") == len(chunk_ids):
            print("No successful responses in the chunk; sleeping 30s", flush=True)
            time.sleep(30)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    parser.add_argument("--model", default="gpt-oss:120b-cloud")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument("--limit", type=int, default=0, help="Random unscored rows per split; 0 means all.")
    parser.add_argument("--sample-seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--probe-sleep", type=int, default=240)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test_x.csv")
    if args.split in {"train", "both"}:
        run_split(train, "tr", args)
    if args.split in {"test", "both"}:
        run_split(test, "te", args)


if __name__ == "__main__":
    main()

