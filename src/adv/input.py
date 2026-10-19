"""Final backtest girdi sözleşmesi — dışarıdan verilen talep tablosunu okur.

Şartname Bölüm 4: Excel (.xlsx), tek sayfa, 6 kolon —
Talep ID | Tarih | Talep Tamamlama Saati | Çıkış Transfer Merkezi |
Varış Transfer Merkezi | Tahmin Edilen Desi

Dosya erişimi (ikisi de desteklenir):
- ortam değişkeni TEKNOFEST_INPUT_FILE (mutlak yol)
- sabit göreli yol data/one_week_backtest.xlsx

Bu modül yalnızca okuma/normalizasyon yapar; planlama mantığına dokunmaz.
Çıktısı, tahmin modülünün ürettiği tabloyla aynı iç şemadır:
[talep_id, cikis, varis, saat, tarih, desi]
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from .data import AdvData, norm

ENV_VAR = "TEKNOFEST_INPUT_FILE"
FALLBACK_REL = Path("data") / "one_week_backtest.xlsx"

COL_ID = "Talep ID"
COL_DATE = "Tarih"
COL_TIME = "Talep Tamamlama Saati"
COL_FROM = "Çıkış Transfer Merkezi"
COL_TO = "Varış Transfer Merkezi"
COL_DESI = "Tahmin Edilen Desi"
REQUIRED_COLUMNS = [COL_ID, COL_DATE, COL_TIME, COL_FROM, COL_TO, COL_DESI]


def _warn(msg: str) -> None:
    print(f"[girdi] UYARI: {msg}", file=sys.stderr)


def resolve_input_path(root: Path) -> Path:
    """Şartnamedeki iki erişim yöntemini sırayla dener."""
    env = os.environ.get(ENV_VAR, "").strip()
    if env:
        p = Path(env).expanduser()
        if not p.is_absolute():
            p = (root / p).resolve()
        if p.is_file():
            return p
        _warn(f"{ENV_VAR}={env} bulunamadı; sabit göreli yola düşülüyor")
    # "kodunuzun çalıştığı dizine göre": önce paket kökü, sonra süreç çalışma dizini
    for cand in ((root / FALLBACK_REL), (Path.cwd() / FALLBACK_REL)):
        p = cand.resolve()
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Girdi dosyası bulunamadı. {ENV_VAR} ortam değişkenini ayarlayın "
        f"veya dosyayı {FALLBACK_REL} yoluna koyun."
    )


# --- kolon eşleme ------------------------------------------------------------
# Değerlendirme veri setinin başlıkları şartname adlarıyla birebir aynı olmayabilir:
# farklı yazım, İngilizce ad, ek kolon, farklı sıra, başlığın ilk satırda olmaması.
# Eşleme üç aşamalı ve her aşama ne yaptığını stderr'e yazar:
#   1) ad eşleşmesi   — şartname adı + eşanlamlıları (aksan/boşluk/noktalama duyarsız)
#   2) parça içerme   — "Çıkış TM Kodu" → Çıkış Transfer Merkezi
#   3) içerik tanıma  — ad hiç tutmazsa kolonun değerlerine bakılır (TM adı, tarih, saat, sayı)

_TR_FOLD = str.maketrans({"ı": "i", "İ": "i", "I": "i"})


def _key(name: object) -> str:
    """Kolon adını karşılaştırma anahtarına indirger: aksan, boşluk, noktalama atılır."""
    t = unicodedata.normalize("NFKD", norm(str(name)))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", t.translate(_TR_FOLD).casefold())


COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    COL_ID: ("talepid", "talepno", "talepkodu", "talepnumarasi", "siparisid", "siparisno",
             "kayitno", "id", "demandid", "orderid", "requestid", "shipmentid"),
    COL_DATE: ("tarih", "taleptarihi", "gun", "date", "day", "demanddate"),
    COL_TIME: ("taleptamamlamasaati", "tamamlamasaati", "talepsaati", "saat", "slot",
               "zaman", "time", "hour", "completiontime", "cutoff"),
    COL_FROM: ("cikistransfermerkezi", "cikistm", "cikis", "cikismerkezi", "kaynak",
               "kalkis", "baslangic", "origin", "origintm", "source", "from", "fromtm"),
    COL_TO: ("varistransfermerkezi", "varistm", "varis", "varismerkezi", "hedef", "hedeftm",
             "destination", "destinationtm", "dest", "to", "totm", "target"),
    COL_DESI: ("tahminedilendesi", "tahmindesi", "desi", "desimiktari", "miktar", "hacim",
               "volume", "quantity", "amount", "predicteddesi", "estimateddesi"),
}

# İçerme aramasında kullanılan ayırt edici parçalar. Kısa kodlar (id, to, from)
# yanlış kolona yapışabildiği için burada yok; onlar yalnız tam ad eşleşmesinde geçerli.
COLUMN_TOKENS: dict[str, tuple[str, ...]] = {
    COL_ID: ("talepid", "talepno", "siparis", "demand", "order"),
    COL_DATE: ("tarih", "date"),
    COL_TIME: ("saat", "time", "hour", "slot"),
    COL_FROM: ("cikis", "kalkis", "kaynak", "origin", "source"),
    COL_TO: ("varis", "hedef", "destination", "target"),
    COL_DESI: ("desi", "hacim", "miktar", "volume", "quantity", "amount"),
}


def _match_by_name(df: pd.DataFrame) -> dict[str, str]:
    """1. aşama — başlık adını şartname adı ya da eşanlamlılarıyla eşle."""
    keys: dict[str, str] = {}
    for c in df.columns:
        keys.setdefault(_key(c), c)          # mükerrer başlıkta ilk gelen kazanır
    mapping: dict[str, str] = {}
    for want in REQUIRED_COLUMNS:
        for alias in (_key(want), *COLUMN_ALIASES[want]):
            actual = keys.get(alias)
            if actual is not None and actual not in mapping.values():
                mapping[want] = actual
                break
    return mapping


def _match_by_token(df: pd.DataFrame, mapping: dict[str, str]) -> None:
    """2. aşama — başlıkta ayırt edici parça arar; birden çok aday varsa dokunmaz."""
    for want in REQUIRED_COLUMNS:
        if want in mapping:
            continue
        claimed = set(mapping.values())
        hits = [c for c in df.columns
                if c not in claimed and any(t in _key(c) for t in COLUMN_TOKENS[want])]
        if len(hits) == 1:
            mapping[want] = hits[0]
            _warn(f"'{hits[0]}' kolonu '{want}' olarak eşleştirildi (ad benzerliği)")


def _content_score(kind: str, values: list, known_tm: set[str]) -> float:
    """Bir kolonun değerlerinin aranan türe uyma oranı (0–1)."""
    if not values:
        return 0.0
    ok = 0
    for v in values:
        try:
            if kind == "tm":
                ok += norm(str(v)) in known_tm
            elif kind == "date":
                parse_date(v)
                ok += 1
            elif kind == "hour":
                if isinstance(v, (_dt.time, _dt.datetime, _dt.timedelta)) or ":" in str(v):
                    parse_hour(v)
                    ok += 1
                elif 0 <= float(v) <= 23 and float(v) == int(float(v)):
                    ok += 1
            elif kind == "desi":
                float(v)
                ok += 1
        except (ValueError, TypeError):
            pass
    return ok / len(values)


def _match_by_content(df: pd.DataFrame, mapping: dict[str, str], data: AdvData) -> None:
    """3. aşama — adı hiç tutmayan kolonu içeriğinden tanı (TM adı, tarih, saat, sayı)."""
    known_tm = {t for pair in data.lanes.index for t in pair}
    for want, kind in ((COL_FROM, "tm"), (COL_TO, "tm"), (COL_DATE, "date"),
                       (COL_TIME, "hour"), (COL_DESI, "desi")):
        if want in mapping:
            continue
        claimed = set(mapping.values())
        best, best_score = None, 0.9        # eşik: kolonun %90'ı türe uymalı
        for c in df.columns:
            if c in claimed:
                continue
            vals = [v for v in df[c].head(200).tolist() if pd.notna(v)]
            score = _content_score(kind, vals, known_tm)
            if score > best_score:
                best, best_score = c, score
        if best is not None:
            mapping[want] = best
            _warn(f"'{best}' kolonu '{want}' olarak eşleştirildi (içerik tanıma)")


def _derive_missing(df: pd.DataFrame, mapping: dict[str, str]) -> None:
    """Hiç bulunamayan iki kolonu türet: saat (tarih alanından), talep ID (sıra numarası)."""
    if COL_TIME not in mapping and COL_DATE in mapping:
        src = df[mapping[COL_DATE]]
        if any(isinstance(v, _dt.datetime) and (v.hour or v.minute)
               for v in src.head(200).tolist()):
            df["_türetilen saat"] = src
            mapping[COL_TIME] = "_türetilen saat"
            _warn("saat kolonu yok; tarih alanındaki saat bilgisi kullanıldı")
    if COL_ID not in mapping:
        df["_türetilen talep ID"] = [f"D{i + 1:05d}" for i in range(len(df))]
        mapping[COL_ID] = "_türetilen talep ID"
        _warn("talep ID kolonu yok; satır sırasına göre D00001... üretildi")


def _match_columns(df: pd.DataFrame, data: AdvData | None = None) -> dict[str, str]:
    """Şartname kolonlarını dosyadaki başlıklara bağlar; ad tutmazsa içerikten tanır."""
    mapping = _match_by_name(df)
    if len(mapping) < len(REQUIRED_COLUMNS):
        _match_by_token(df, mapping)
    if data is not None and len(mapping) < len(REQUIRED_COLUMNS):
        _match_by_content(df, mapping, data)
    _derive_missing(df, mapping)

    missing = [c for c in REQUIRED_COLUMNS if c not in mapping]
    if missing:
        raise ValueError(
            "Girdi dosyasında beklenen kolon(lar) bulunamadı: " + ", ".join(missing)
            + f" | dosyadaki kolonlar: {list(df.columns)}"
        )
    if [mapping[c] for c in REQUIRED_COLUMNS] != list(df.columns[:len(REQUIRED_COLUMNS)]):
        _warn("kolon adları/sırası şartname şemasından farklı; kullanılan eşleme → "
              + " · ".join(f"{w} ← {mapping[w]}" for w in REQUIRED_COLUMNS))
    return mapping


def _find_header_row(path: Path) -> pd.DataFrame | None:
    """Başlık ilk satırda değilse (üstte başlık/boş satır) doğru satırı arayıp yeniden okur."""
    raw = pd.read_excel(path, sheet_name=0, engine="calamine", header=None, nrows=12)
    for i in range(len(raw)):
        probe = pd.DataFrame(columns=[str(v) for v in raw.iloc[i].tolist()])
        if len(_match_by_name(probe)) >= 4:
            _warn(f"başlık satırı dosyanın {i + 1}. satırında bulundu; üstü atlandı")
            return pd.read_excel(path, sheet_name=0, engine="calamine", header=i)
    return None


def parse_date(v) -> _dt.date:
    """gg.aa.yyyy metni, datetime/Timestamp veya Excel seri numarasını tarihe çevirir."""
    if isinstance(v, _dt.datetime):
        return v.date()
    if isinstance(v, _dt.date):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(v))).date()
    s = str(v).strip()
    if not s or s.lower() in {"nan", "nat", "none"}:
        raise ValueError("boş tarih")
    # şartname formatı gg.aa.yyyy → dayfirst; ISO (yyyy-aa-gg) girdiler de kabul edilir
    return pd.to_datetime(s, dayfirst=("-" not in s)).date()


def parse_hour(v) -> tuple[int, bool]:
    """ss:dd:ss metni, time/datetime/timedelta veya Excel gün-kesrini saate çevirir.

    Dönüş: (saat, dakika_atıldı_mı). Planlayıcı saat çözünürlüğünde çalıştığından
    dakika aşağı yuvarlanır — teslim penceresini erkene çeker, yani konservatiftir.
    """
    if isinstance(v, _dt.datetime):
        return v.hour, (v.minute != 0 or v.second != 0)
    if isinstance(v, _dt.time):
        return v.hour, (v.minute != 0 or v.second != 0)
    if isinstance(v, (pd.Timedelta, _dt.timedelta)):
        total = pd.Timedelta(v).total_seconds()
        return int(total // 3600) % 24, (total % 3600 != 0)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        if 0.0 <= f < 1.0:                      # Excel gün kesri (0.375 = 09:00)
            total = round(f * 86400)
            return int(total // 3600) % 24, (total % 3600 != 0)
        return int(f) % 24, (f != int(f))       # düz saat sayısı
    s = str(v).strip()
    if not s or s.lower() in {"nan", "nat", "none"}:
        raise ValueError("boş saat")
    if ":" in s:
        head = s.split()[-1] if " " in s else s   # "1900-01-01 09:00:00" gibi girdiler
        parts = head.split(":")
        hh = int(float(parts[0])) % 24
        rest = any(int(float(p)) for p in parts[1:] if p)
        return hh, rest
    return int(float(s)) % 24, False


def load_demand(path: Path, data: AdvData) -> pd.DataFrame:
    """Talep tablosunu oku, doğrula, iç şemaya çevir.

    Plan üretimini engellemeyecek kusurlar (bilinmeyen hat, bozuk satır, mükerrer ID)
    stderr'e uyarı olarak yazılır ve ilgili satır atlanır; çalıştırma sürdürülür.
    """
    df = pd.read_excel(path, sheet_name=0, engine="calamine")
    if len(_match_by_name(df)) < 4:         # başlık ilk satırda olmayabilir
        retry = _find_header_row(path)
        if retry is not None:
            df = retry
    try:
        cols = _match_columns(df, data)
    except ValueError:
        retry = _find_header_row(path)
        if retry is None:
            raise
        df = retry
        cols = _match_columns(df, data)

    known_lanes = set(data.lanes.index)
    rows, seen_ids = [], set()
    bad_rows = unknown_lanes = self_lanes = dup_ids = 0
    minute_dropped = False

    series = [df[cols[c]] for c in REQUIRED_COLUMNS]
    for vals in zip(*series):
        rec = dict(zip(REQUIRED_COLUMNS, vals))
        try:
            tid = str(rec[COL_ID]).strip()
            tarih = parse_date(rec[COL_DATE])
            saat, dropped = parse_hour(rec[COL_TIME])
            cikis, varis = norm(rec[COL_FROM]), norm(rec[COL_TO])
            desi = float(rec[COL_DESI])
        except (ValueError, TypeError, KeyError):
            bad_rows += 1
            continue
        if not tid or tid.lower() in {"nan", "none"}:
            bad_rows += 1
            continue
        if desi != desi:                    # boş desi hücresi NaN olarak gelir
            bad_rows += 1
            continue
        minute_dropped = minute_dropped or dropped
        if cikis == varis:
            self_lanes += 1
            continue
        if (cikis, varis) not in known_lanes:
            unknown_lanes += 1
            continue
        if tid in seen_ids:
            dup_ids += 1
            tid = f"{tid}#{dup_ids + 1}"
        seen_ids.add(tid)
        rows.append((tid, cikis, varis, saat, tarih, max(desi, 0.0)))

    if bad_rows:
        _warn(f"{bad_rows} satır okunamadı (bozuk tarih/saat/desi) — atlandı")
    if self_lanes:
        _warn(f"{self_lanes} satırda çıkış = varış — atlandı")
    if unknown_lanes:
        _warn(f"{unknown_lanes} satır hat matrisinde olmayan TM çifti içeriyor — atlandı")
    if dup_ids:
        _warn(f"{dup_ids} mükerrer Talep ID — sonrakilere '#n' eki verildi")
    if minute_dropped:
        _warn("saat alanında dakika/saniye bilgisi var — saat çözünürlüğüne yuvarlandı")
    if not rows:
        raise ValueError(f"Girdi dosyasında işlenebilir talep satırı yok: {path}")

    out = pd.DataFrame(rows, columns=["talep_id", "cikis", "varis", "saat", "tarih", "desi"])
    return out.sort_values(["tarih", "saat", "cikis", "varis"]).reset_index(drop=True)
