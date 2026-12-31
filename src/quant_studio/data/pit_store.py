from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import json
from pathlib import Path
from typing import Any

from quant_studio.config.markets import normalize_ticker


def _to_iso_date(val: str | date | datetime) -> str:
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    return str(val).strip()[:10]


@dataclass(frozen=True)
class PITRecord:
    ticker: str
    namespace: str          # e.g. "fundamentals", "earnings", "hk_sentiment", "macro"
    effective_date: str     # 财报/事件归属期 (YYYY-MM-DD)
    published_at: str       # 市场实际可见/发布日期 (YYYY-MM-DD)，严格用于防前视过滤
    payload: dict[str, Any]


class PITSnapshotStore:
    """
    机构级 Point-in-Time (PIT) 历史快照存储（JSONL 追加写入）：
    - 严格按 published_at <= as_of_date 检索，杜绝财务重述或未来事件泄漏到历史回测；
    - 同一天多次修正按最新一条记录生效。
    """

    def __init__(self, path: str | Path = "data/pit_snapshots.jsonl") -> None:
        self.path = Path(path)

    def append(
        self,
        ticker: str,
        namespace: str,
        payload: dict[str, Any],
        *,
        effective_date: str | date | datetime,
        published_at: str | date | datetime,
    ) -> PITRecord:
        rec = PITRecord(
            ticker=normalize_ticker(ticker),
            namespace=namespace.strip().lower(),
            effective_date=_to_iso_date(effective_date),
            published_at=_to_iso_date(published_at),
            payload=dict(payload),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ticker": rec.ticker,
                        "namespace": rec.namespace,
                        "effective_date": rec.effective_date,
                        "published_at": rec.published_at,
                        "payload": rec.payload,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return rec

    def _load_all(self) -> list[PITRecord]:
        if not self.path.exists():
            return []
        records: list[PITRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            records.append(
                PITRecord(
                    ticker=normalize_ticker(raw["ticker"]),
                    namespace=str(raw["namespace"]).strip().lower(),
                    effective_date=str(raw["effective_date"]),
                    published_at=str(raw["published_at"]),
                    payload=dict(raw.get("payload") or {}),
                )
            )
        return records

    def get_as_of(
        self,
        ticker: str,
        namespace: str,
        as_of_date: str | date | datetime,
    ) -> PITRecord | None:
        """严格返回在 as_of_date 当日或之前已经公开（published_at <= as_of_date）的最新快照。"""
        sym = normalize_ticker(ticker)
        ns = namespace.strip().lower()
        cutoff = _to_iso_date(as_of_date)

        matched: list[tuple[str, int, PITRecord]] = []
        for idx, rec in enumerate(self._load_all()):
            if rec.ticker == sym and rec.namespace == ns and rec.published_at <= cutoff:
                matched.append((rec.published_at, idx, rec))

        if not matched:
            return None
        matched.sort(key=lambda x: (x[0], x[1]))
        return matched[-1][2]


@dataclass(frozen=True)
class UniverseMemberInterval:
    ticker: str
    start_date: str              # 纳入股票池日期 (YYYY-MM-DD)
    end_date: str | None = None  # 剔除或退市日期 (None 表示仍在池中)
    reason: str = "active"       # active / delisted / index_removed


class PointInTimeUniverse:
    """
    无幸存者偏差（Survivorship-Bias-Free）历史股票池管理器：
    记录每只标的的纳入与剔除/退市区间，历史任意时点只返回当时真实可交易的成分股。
    """

    def __init__(self, intervals: list[UniverseMemberInterval]) -> None:
        self.intervals = [
            UniverseMemberInterval(
                ticker=normalize_ticker(m.ticker),
                start_date=_to_iso_date(m.start_date),
                end_date=_to_iso_date(m.end_date) if m.end_date else None,
                reason=m.reason,
            )
            for m in intervals
        ]

    def members_as_of(self, as_of_date: str | date | datetime) -> list[str]:
        dt = _to_iso_date(as_of_date)
        seen: set[str] = set()
        active: list[str] = []
        for m in self.intervals:
            if m.start_date <= dt and (m.end_date is None or dt <= m.end_date):
                if m.ticker not in seen:
                    seen.add(m.ticker)
                    active.append(m.ticker)
        return active
