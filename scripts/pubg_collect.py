"""PUBG 경기 기록 수집 (11/29 사용자 결정, CLAUDE.md 13장 "별도: PUBG 기록 수집 스크립트").

- 에란겔(`Baltic_Main`)의 일반·경쟁전(`official`, `competitive`) 경기만 모은다. 사용자 지정 경기는 뺀다.
- API 키는 환경 변수 `PUBG_API_KEY`, 없으면 `%USERPROFILE%\\.ariadne\\pubg_api_key.txt`에서 읽는다. 키는 출력하거나 저장하지 않는다.
- 선수 이름과 계정은 저장할 때 경기별 가명(`p` + 해시 10자)으로 바꾼다. 같은 경기 안에서는 같은 사람이 같은 가명이다.
- 경기 ID의 sha256 첫 바이트가 짝수면 보정용(calibration), 홀수면 평가용(evaluation)이다 (CLAUDE.md 1장: 경기 단위 50/50).
  보정용은 고도 지도·배치 점수 확인에, 평가용은 평가 판에 쓴다. 학습에는 쓰지 않는다.
- API는 최근 14일치만 준다. 표본 목록(`/samples`)은 1분에 10번 제한이라 요청 사이를 7초 띄운다.

실행:
  python scripts/pubg_collect.py --target 100 --days 7
결과: outputs/pubg/telemetry/<경기 ID>.json.gz, outputs/pubg/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "pubg"
BASE = "https://api.pubg.com"
UA = "ariadne-research-client"
MAPS = ("Baltic_Main",)
TYPES = ("official", "competitive")
SAMPLE_GAP_S = 7.0
NAME_KEYS = ("name", "accountId", "killerName", "victimName", "attackerName")
FIELDS = ["match_id", "split", "created_at", "map", "game_mode", "match_type", "duration_s", "teams", "players_user",
          "players_ai", "events", "positions", "kills", "file", "sample_day"]


def api_key() -> str:
    key = os.environ.get("PUBG_API_KEY")
    if not key:
        path = Path(os.environ["USERPROFILE"]) / ".ariadne" / "pubg_api_key.txt"
        key = path.read_text(encoding="ascii").strip()
    if key.count(".") != 2:
        raise SystemExit("API 키 형식이 아닙니다 (내용은 출력하지 않음)")
    return key


def split_of(match_id: str) -> str:
    return "calibration" if hashlib.sha256(match_id.encode("utf-8")).digest()[0] % 2 == 0 else "evaluation"


def pseudonymize(events: Any, match_id: str) -> Any:
    """이름·계정 값과 'account.'으로 시작하는 문자열을 경기별 가명으로 바꾼다."""
    cache: dict[str, str] = {}

    def alias(value: str) -> str:
        if value not in cache:
            cache[value] = "p" + hashlib.sha256(f"{match_id}|{value}".encode("utf-8")).hexdigest()[:10]
        return cache[value]

    def walk(o: Any, key: str | None = None) -> Any:
        if isinstance(o, dict):
            return {k: walk(v, k) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v, key) for v in o]
        if isinstance(o, str) and o and (key in NAME_KEYS or o.startswith("account.")):
            return alias(o)
        return o

    return walk(events)


def _get(url: str, key: str | None) -> tuple[bytes, Any]:
    headers = {"Accept-Encoding": "gzip", "User-Agent": UA}
    if key is not None:
        headers.update({"Authorization": f"Bearer {key}", "Accept": "application/vnd.api+json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip" or body[:2] == b"\x1f\x8b":
                    body = gzip.decompress(body)
                return body, r.headers
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"요청 실패: {url.split('?')[0]}")


def sample_ids(key: str, day: dt.date) -> list[str]:
    start = dt.datetime.combine(day, dt.time(0, 0)).strftime("%Y-%m-%dT%H:%M:%SZ")
    body, _ = _get(f"{BASE}/shards/steam/samples?filter[createdAt-start]={start}", key)
    data = json.loads(body)
    return [m["id"] for m in data["data"]["relationships"]["matches"]["data"]]


def summarize(events: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    kinds = Counter(e["_T"] for e in events)
    start = next((e for e in events if e["_T"] == "LogMatchStart"), None)
    chars = [c["character"] for c in start["characters"]] if start else []
    return {"teams": len({c["teamId"] for c in chars}), "players_user": sum(c.get("type") == "user" for c in chars),
            "players_ai": sum(c.get("type") == "user_ai" for c in chars), "events": len(events),
            "positions": kinds["LogPlayerPosition"], "kills": kinds["LogPlayerKillV2"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=100, help="모을 에란겔 경기 수 (이미 모은 것 포함)")
    parser.add_argument("--days", type=int, default=7, help="오늘부터 며칠 전까지 날마다 고르게 모을지 (최대 14)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    key = api_key()
    tel_dir = OUT / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.csv"
    have = set()
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as f:
            have = {r["match_id"] for r in csv.DictReader(f)}
    else:
        with manifest.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    need = args.target - len(have)
    # 표본 목록은 시작 시각이 24시간 넘게 지난 날(UTC)만 받는다 (어제 UTC 0시는 400 오류). 14일 경계는 피한다
    utc_today = dt.datetime.now(dt.timezone.utc).date()
    days = [utc_today - dt.timedelta(days=d) for d in range(2, min(args.days, 12) + 2)]
    per_day = -(-max(need, 0) // len(days))
    print(f"이미 {len(have)}경기, 더 모을 것 {max(need, 0)}경기, 날마다 최대 {per_day}경기 ({days[-1]}~{days[0]})", flush=True)
    got = 0
    for i, day in enumerate(days):
        if got >= need:
            break
        if i:
            time.sleep(SAMPLE_GAP_S)
        ids = sample_ids(key, day)
        taken = 0
        for mid in ids:
            if got >= need or taken >= per_day:
                break
            if mid in have:
                continue
            body, _ = _get(f"{BASE}/shards/steam/matches/{mid}", key)
            m = json.loads(body)
            a = m["data"]["attributes"]
            if a["mapName"] not in MAPS or a["matchType"] not in TYPES or a.get("isCustomMatch"):
                continue
            url = next(x["attributes"]["URL"] for x in m["included"] if x["type"] == "asset")
            raw, _ = _get(url, None)
            events = pseudonymize(json.loads(raw), mid)
            path = tel_dir / f"{mid}.json.gz"
            path.write_bytes(gzip.compress(json.dumps(events, ensure_ascii=False).encode("utf-8")))
            row = {"match_id": mid, "split": split_of(mid), "created_at": a["createdAt"], "map": a["mapName"],
                   "game_mode": a["gameMode"], "match_type": a["matchType"], "duration_s": a["duration"],
                   **summarize(events, a), "file": str(path.relative_to(ROOT)), "sample_day": day.isoformat()}
            with manifest.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
            have.add(mid)
            got += 1
            taken += 1
        print(f"{day}: 표본 {len(ids)}경기 중 {taken}경기 저장 (합 {len(have)})", flush=True)
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    c = Counter((r["split"], r["match_type"]) for r in rows)
    print(f"끝: {len(rows)}경기, 나눔 {dict(c)}", flush=True)


if __name__ == "__main__":
    main()
