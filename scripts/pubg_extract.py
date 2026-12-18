"""배그 기록에서 판을 만드는 데 필요한 것만 경기마다 뽑는다 (11/29). 이름·계정은 쓰지 않는다.

- 착지: (경기 시작 뒤 초, x, y, 선수 종류)
- 킬: (초, 킬한 사람 x·y, 죽은 사람 x·y, 거리 m, 킬한 사람 종류, 죽은 사람 종류). 자기장·낙사 등 킬한 사람이 없는 킬은 뺀다.
- 자기장: (초, 현재 원 x·y·반지름, 다음 원 x·y·반지름). `LogGameStatePeriodic`에서.
- 자기장 피해: 단계별 초당 피해 (보정용에서만 씀).
- 경기 끝 시각.
좌표는 cm 그대로 둔다.

보정용 경기에서 봇 위협 배율도 잰다: (봇이 사람을 죽인 수 ÷ 봇 수) ÷ (사람이 사람을 죽인 수 ÷ 사람 수), 일반전만.

실행: python scripts/pubg_extract.py
결과: outputs/pubg/matches/<id>.json, outputs/pubg/calibration.json
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBG = ROOT / "outputs" / "pubg"
OUT = PUBG / "matches"


def _t(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def extract(path: Path) -> dict:
    events = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    start = next(_t(e["_D"]) for e in events if e["_T"] == "LogMatchStart")
    end_ev = [e for e in events if e["_T"] == "LogMatchEnd"]
    end = _t(end_ev[0]["_D"]) if end_ev else max(_t(e["_D"]) for e in events)
    landings, kills, zones = [], [], []
    seen: set[str] = set()
    players: dict[str, str] = {}
    for e in events:
        kind = e["_T"]
        if kind == "LogParachuteLanding":
            c = e["character"]
            if c.get("type") in ("user", "user_ai") and c["name"] not in seen:
                seen.add(c["name"])
                loc = c["location"]
                landings.append([round(_t(e["_D"]) - start, 1), loc["x"], loc["y"], c["type"]])
        elif kind == "LogPlayerPosition":
            c = e["character"]
            if c.get("type") in ("user", "user_ai"):
                players[c["name"]] = c["type"]
        elif kind == "LogPlayerKillV2":
            k, v = e.get("killer"), e.get("victim")
            if not k or not v or k.get("type") not in ("user", "user_ai"):
                continue
            dist = (e.get("killerDamageInfo") or {}).get("distance")
            kills.append([round(_t(e["_D"]) - start, 1), k["location"]["x"], k["location"]["y"],
                          v["location"]["x"], v["location"]["y"],
                          round((dist or 0.0) / 100.0, 1), k["type"], v.get("type")])
        elif kind == "LogGameStatePeriodic":
            g = e["gameState"]
            s, w = g["safetyZonePosition"], g["poisonGasWarningPosition"]
            zones.append([round(_t(e["_D"]) - start, 1), s["x"], s["y"], g["safetyZoneRadius"],
                          w["x"], w["y"], g["poisonGasWarningRadius"]])
    return {"start": start, "duration_s": round(end - start, 1), "landings": landings, "kills": kills, "zones": zones,
            "players": {"user": sum(t == "user" for t in players.values()), "user_ai": sum(t == "user_ai" for t in players.values())}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(PUBG / "manifest.csv", encoding="utf-8")))
    bot_kills = human_kills = bots = humans = 0
    for r in rows:
        rec = extract(ROOT / r["file"].replace("\\", "/"))
        rec.update(match_id=r["match_id"], split=r["split"], match_type=r["match_type"], game_mode=r["game_mode"])
        (OUT / f"{r['match_id']}.json").write_text(json.dumps(rec), encoding="utf-8")
        if r["split"] == "calibration" and r["match_type"] == "official":
            bots += rec["players"]["user_ai"]
            humans += rec["players"]["user"]
            bot_kills += sum(k[6] == "user_ai" and k[7] == "user" for k in rec["kills"])
            human_kills += sum(k[6] == "user" and k[7] == "user" for k in rec["kills"])
    scale = (bot_kills / max(bots, 1)) / max(human_kills / max(humans, 1), 1e-9)
    calib = {"bot_scale": round(scale, 4), "bots": bots, "humans": humans,
             "bot_kills_of_humans": bot_kills, "human_kills_of_humans": human_kills,
             "note": "보정용 일반전에서 잰 봇 위협 배율 (11/29). 봇 한 명이 사람을 죽인 수 / 사람 한 명이 사람을 죽인 수"}
    (PUBG / "calibration.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"경기 {len(rows)}개 → {OUT}")
    print("봇 위협 배율:", calib)


if __name__ == "__main__":
    main()
