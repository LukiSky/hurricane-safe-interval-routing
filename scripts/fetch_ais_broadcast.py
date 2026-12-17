#!/usr/bin/env python3
"""
Fetch NOAA/MarineCadastre AIS *broadcast points* (daily CSVs).

Source: https://marinecadastre.gov/accessais/
Files:  https://coast.noaa.gov/htdata/CMSP/AISDataHandler/<YYYY>/AIS_<YYYY>_<MM>_<DD>.zip

This is the point-level companion to the AISVesselTracks<YYYY>.zip line product
already in Datasets/. One zip per day, each holding a single CSV.

Schema
------
2018+ : MMSI,BaseDateTime,LAT,LON,SOG,COG,Heading,VesselName,IMO,CallSign,
        VesselType,Status,Length,Width,Draft,Cargo,TransceiverClass
2017  : same, minus TransceiverClass

Modes
-----
raw      keep the daily .zip as downloaded              (~90 MB - 420 MB/day)
parquet  stream the CSV through optional spatial/vessel filters into a
         columnar .parquet, then delete the zip         (usually <1% of raw)

Parquet mode is the one to use if you only care about a region: a year of
CONUS-wide data is ~110 GB of zips, but a Gulf-of-Mexico bounding box is a
couple of GB.

Examples
--------
# All of 2018 (smallest year, 32.5 GB), raw zips:
python3 scripts/fetch_ais_broadcast.py --years 2018

# Four years, Gulf of Mexico only, as Parquet, zips discarded after conversion:
python3 scripts/fetch_ais_broadcast.py --years 2017 2018 2023 2024 \
    --mode parquet --bbox -98 18 -80 31

# One week, to eyeball the data first:
python3 scripts/fetch_ais_broadcast.py --start 2023-06-01 --end 2023-06-07

# What would be downloaded, and how big, without downloading:
python3 scripts/fetch_ais_broadcast.py --years 2023 --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib

BASE = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler"
USER_AGENT = "ais-broadcast-fetch/1.0 (research; python-urllib)"

# Columns the CSVs may contain, and how to store them in Parquet.
# 2017 lacks TransceiverClass; anything absent is simply skipped.
# Nullable extension dtypes throughout: a single malformed field should not
# abort a day. Parquet dictionary-encodes the low-cardinality strings anyway,
# so pandas "category" buys nothing and risks per-chunk schema drift.
DTYPES = {
    "MMSI": "Int32",
    "LAT": "float64",
    "LON": "float64",
    "SOG": "float32",
    "COG": "float32",
    "Heading": "float32",
    "VesselName": "string",
    "IMO": "string",
    "CallSign": "string",
    "VesselType": "Int32",
    "Status": "Int16",
    "Length": "float32",
    "Width": "float32",
    "Draft": "float32",
    "Cargo": "Int32",
    "TransceiverClass": "string",
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} PB"


# --------------------------------------------------------------------------
# date handling
# --------------------------------------------------------------------------

def daterange(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def resolve_dates(args) -> list[dt.date]:
    dates: list[dt.date] = []
    if args.years:
        for y in args.years:
            dates += list(daterange(dt.date(y, 1, 1), dt.date(y, 12, 31)))
    if args.start or args.end:
        if not (args.start and args.end):
            sys.exit("--start and --end must be given together")
        s = dt.date.fromisoformat(args.start)
        e = dt.date.fromisoformat(args.end)
        if e < s:
            sys.exit("--end is before --start")
        dates += list(daterange(s, e))
    if not dates:
        sys.exit("nothing selected: pass --years and/or --start/--end")
    if args.months:
        dates = [d for d in dates if d.month in set(args.months)]
        if not dates:
            sys.exit("--months excluded every selected day")
    return sorted(set(dates))


def url_for(d: dt.date) -> str:
    return f"{BASE}/{d.year}/AIS_{d:%Y_%m_%d}.zip"


# --------------------------------------------------------------------------
# manifest: lets the run be interrupted and resumed
# --------------------------------------------------------------------------

class Manifest:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.done: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self.done[rec["date"]] = rec
                    except json.JSONDecodeError:
                        continue

    def status(self, d: dt.date) -> str | None:
        rec = self.done.get(d.isoformat())
        return rec["status"] if rec else None

    def record(self, d: dt.date, status: str, **extra) -> None:
        rec = {"date": d.isoformat(), "status": status,
               "at": dt.datetime.now().isoformat(timespec="seconds"), **extra}
        with self.lock:
            self.done[d.isoformat()] = rec
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------

def head(url: str, timeout: int = 45) -> tuple[int, int | None]:
    """Return (http_status, content_length). 404 means NOAA has no such day."""
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            cl = r.headers.get("Content-Length")
            return r.status, int(cl) if cl else None
    except urllib.error.HTTPError as e:
        return e.code, None


def download(url: str, dest: str, expected: int | None, timeout: int = 900,
             stalls: int = 8) -> int:
    """
    Download to dest.part then rename, resuming a partial file if one is there.

    NOAA closes long transfers under load, and these are 250-450 MB days. A
    single-shot GET that starts over from byte zero every time the connection
    drops will never finish one: in practice the server cuts the stream after a
    few megabytes, so the odds of getting the whole file in one piece are close
    to nil no matter how many times it is retried.

    So a broken transfer continues with a Range request instead of restarting.
    `stalls` bounds how many consecutive reconnects may fail to move the file
    forward, which is what separates "slow and lossy" from "actually dead".
    """
    part = dest + ".part"
    got = os.path.getsize(part) if os.path.exists(part) else 0
    if expected and got > expected:
        # Left over from a different, larger file. Nothing to resume from.
        os.remove(part)
        got = 0
    idle = 0

    while expected is None or got < expected:
        headers = {"User-Agent": USER_AGENT}
        if got:
            headers["Range"] = f"bytes={got}-"
        before = got
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                # A server that ignores Range answers 200 with the whole file.
                # Appending that to what we already have would silently produce
                # a corrupt archive, so fall back to starting over.
                append = got > 0 and r.status == 206
                if not append:
                    got = 0
                with open(part, "ab" if append else "wb") as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
        except Exception:
            if expected is None:
                raise
            got = os.path.getsize(part) if os.path.exists(part) else 0

        if expected is None:
            break
        if got > before:
            idle = 0
            continue
        idle += 1
        if idle >= stalls:
            raise IOError(f"stalled at {got:,} of {expected:,} bytes")
        time.sleep(min(2 * idle, 15))

    if expected and got != expected:
        raise IOError(f"short read: got {got} of {expected} bytes")
    if not zipfile.is_zipfile(part):
        # Complete but unreadable: resuming cannot repair it, so start clean.
        os.remove(part)
        raise IOError("downloaded file is not a valid zip")
    os.replace(part, dest)
    return got


# --------------------------------------------------------------------------
# csv -> parquet with filters
# --------------------------------------------------------------------------

def _chunks_until_damage(reader, trunc: list):
    """
    Yield CSV chunks, stopping at the first decompression fault.

    A generator rather than a try around the loop body, so the caller's filter
    and write logic stays exactly as it is for the normal case. The reason is
    appended to `trunc` so the caller can report the day as incomplete instead
    of passing it off as whole.
    """
    while True:
        try:
            yield next(reader)
        except StopIteration:
            return
        except (zlib.error, zipfile.BadZipFile, EOFError) as e:
            trunc.append(str(e))
            return


def to_parquet(zip_path: str, out_path: str, args) -> tuple[int, int, str | None]:
    """Stream the CSV out of the zip, apply filters, write Parquet.

    Returns (rows_kept, rows_read, truncated_reason). `truncated_reason` is
    None for a clean read, or the decompression error that cut the day short.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    mmsi_keep = None
    if args.mmsi_file:
        with open(args.mmsi_file) as fh:
            mmsi_keep = {int(x) for x in fh.read().split() if x.strip().isdigit()}

    vtypes = set(args.vessel_types) if args.vessel_types else None

    tmp_out = out_path + ".part"
    writer = None
    kept = read = 0

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise IOError(f"no CSV inside {zip_path}")
        with zf.open(names[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            # Consume the header ourselves so `names=` can drive the dtypes;
            # the stream is forward-only, so read_csv picks up at row 1.
            usecols = text.readline().rstrip("\r\n").split(",")
            dtypes = {c: DTYPES[c] for c in usecols if c in DTYPES}

            # A handful of rows in some daily files carry extra fields — an
            # unescaped comma in a vessel name is the usual cause. Skipping
            # them costs a few positions out of eight million; treating them
            # as fatal costs the entire day, and did: several days of October
            # and November 2024 were missing over one bad line each.
            #
            # "skip" rather than "warn" deliberately. pandas raises a
            # ParserWarning per bad line, and a warning raised from inside the
            # C parser on a worker thread surfaces as an unrelated-looking
            # "returned a result with an exception set" and kills the day. The
            # count that matters is reported anyway: rows_read against the
            # source total.
            reader = pd.read_csv(
                text, names=usecols, dtype=dtypes,
                parse_dates=["BaseDateTime"],
                chunksize=args.chunk_rows, low_memory=False,
                on_bad_lines="skip",
            )

            # A few of NOAA's published archives are damaged — 2024-10-18 and
            # its neighbours fail a CRC check on a clean, complete, byte-exact
            # download, so this is the source and not the transfer. Everything
            # before the damaged block decompresses correctly, and that is most
            # of a day. Keeping it beats discarding twenty-odd hours of the
            # Gulf fleet over a fault near the end of the file, so the read
            # stops at the fault and the day is recorded as truncated.
            for chunk in _chunks_until_damage(reader, trunc := []):
                read += len(chunk)
                if args.bbox:
                    lon0, lat0, lon1, lat1 = args.bbox
                    chunk = chunk[
                        chunk["LON"].between(lon0, lon1)
                        & chunk["LAT"].between(lat0, lat1)
                    ]
                if vtypes is not None and "VesselType" in chunk:
                    chunk = chunk[chunk["VesselType"].isin(vtypes)]
                if mmsi_keep is not None:
                    chunk = chunk[chunk["MMSI"].isin(mmsi_keep)]
                if chunk.empty:
                    continue

                table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(
                        tmp_out, table.schema, compression=args.compression
                    )
                writer.write_table(table)
                kept += len(chunk)

    if writer is not None:
        writer.close()
        os.replace(tmp_out, out_path)
    else:
        # No rows survived the filters. Leave a marker so resume skips the day.
        open(out_path + ".empty", "w").close()
        if os.path.exists(tmp_out):
            os.remove(tmp_out)

    return kept, read, (trunc[0] if trunc else None)


# --------------------------------------------------------------------------
# per-day worker
# --------------------------------------------------------------------------

def free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def handle_day(d: dt.date, args, manifest: Manifest, stop: threading.Event) -> dict:
    if stop.is_set():
        return {"date": d, "status": "aborted"}

    prior = manifest.status(d)
    if prior in ("ok", "missing", "empty"):
        return {"date": d, "status": "skip", "prior": prior}

    year_dir = os.path.join(args.out, str(d.year))
    os.makedirs(year_dir, exist_ok=True)
    zip_path = os.path.join(year_dir, f"AIS_{d:%Y_%m_%d}.zip")
    pq_path = os.path.join(year_dir, f"AIS_{d:%Y_%m_%d}.parquet")

    if args.mode == "parquet" and (os.path.exists(pq_path)
                                   or os.path.exists(pq_path + ".empty")):
        manifest.record(d, "ok", note="already present")
        return {"date": d, "status": "skip"}
    if args.mode == "raw" and os.path.exists(zip_path) and zipfile.is_zipfile(zip_path):
        manifest.record(d, "ok", bytes=os.path.getsize(zip_path),
                        note="already present")
        return {"date": d, "status": "skip"}

    url = url_for(d)

    for attempt in range(1, args.retries + 1):
        if stop.is_set():
            return {"date": d, "status": "aborted"}
        try:
            code, size = head(url)
            if code == 404:
                manifest.record(d, "missing", http=404)
                log(f"  -- {d}  not published by NOAA (404)")
                return {"date": d, "status": "missing"}
            if code != 200:
                raise IOError(f"HTTP {code}")

            if free_gb(args.out) < args.min_free_gb:
                stop.set()
                log(f"!! stopping: free space below --min-free-gb "
                    f"({free_gb(args.out):.1f} GB)")
                return {"date": d, "status": "no_space"}

            # A zip kept by an earlier run is as good as a fresh one, and
            # these are 300-400 MB each. Only fetch again if it is absent, the
            # wrong size, or unreadable — otherwise a day that failed in the
            # CSV stage would pay for the download a second time.
            if (os.path.exists(zip_path) and zipfile.is_zipfile(zip_path)
                    and (not size or os.path.getsize(zip_path) == size)):
                got = os.path.getsize(zip_path)
            else:
                got = download(url, zip_path, size)

            if args.mode == "raw":
                manifest.record(d, "ok", bytes=got)
                log(f"  ok {d}  {human(got)}")
                return {"date": d, "status": "ok", "bytes": got}

            kept, total, truncated = to_parquet(zip_path, pq_path, args)
            if not args.keep_zip:
                os.remove(zip_path)

            # A salvaged day looks like any other parquet on disk, so without
            # a marker beside it every downstream stat would count it as a
            # whole day and quietly overstate coverage. The reason is written
            # into the file so it can be read back without the manifest.
            if truncated:
                with open(pq_path + ".partial", "w") as fh:
                    fh.write(truncated + "\n")
            elif os.path.exists(pq_path + ".partial"):
                os.remove(pq_path + ".partial")

            out_bytes = os.path.getsize(pq_path) if os.path.exists(pq_path) else 0
            manifest.record(d, "ok" if kept else "empty",
                            rows_kept=kept, rows_read=total, bytes=out_bytes,
                            truncated=truncated)
            log(f"  {'~~' if truncated else 'ok'} {d}  {kept:,}/{total:,} rows kept  "
                f"({human(got)} zip -> {human(out_bytes)} parquet)"
                + (f"  PARTIAL: {truncated}" if truncated else ""))
            return {"date": d, "status": "ok", "bytes": out_bytes,
                    "rows": kept, "downloaded": got, "truncated": truncated}

        except Exception as e:  # noqa: BLE001 - retry anything transient
            # The half-written parquet is worthless, but the half-downloaded
            # zip is exactly what the next attempt resumes from — deleting it
            # is what made large days unfetchable.
            if os.path.exists(pq_path + ".part"):
                os.remove(pq_path + ".part")
            if attempt == args.retries:
                manifest.record(d, "failed", error=repr(e))
                log(f"  XX {d}  failed after {attempt} attempts: {e}")
                return {"date": d, "status": "failed", "error": str(e)}
            backoff = min(args.backoff * 2 ** (attempt - 1), 120)
            log(f"  .. {d}  attempt {attempt} failed ({e}); retrying in {backoff}s")
            time.sleep(backoff)

    return {"date": d, "status": "failed"}


# --------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(
        description="Download NOAA/MarineCadastre AIS broadcast points.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples\n--------\n")[-1],
    )
    p.add_argument("--years", type=int, nargs="+", help="whole calendar years")
    p.add_argument("--start", help="ISO date, use with --end")
    p.add_argument("--end", help="ISO date, use with --start")
    p.add_argument("--months", type=int, nargs="+", metavar="M",
                   help="keep only these months, e.g. --months 8 9 10 11 for "
                        "the Atlantic hurricane season")
    p.add_argument("--out", default="Datasets/AISBroadcast",
                   help="output root (default: %(default)s)")
    p.add_argument("--mode", choices=("raw", "parquet"), default="raw",
                   help="raw keeps the zips; parquet filters and shrinks them")
    p.add_argument("--bbox", type=float, nargs=4,
                   metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                   help="spatial filter, parquet mode only")
    p.add_argument("--vessel-types", type=int, nargs="+",
                   help="keep only these VesselType codes, parquet mode only")
    p.add_argument("--mmsi-file",
                   help="file of MMSIs (whitespace separated) to keep")
    p.add_argument("--keep-zip", action="store_true",
                   help="in parquet mode, also keep the source zip. Costs ~3x "
                        "the disk but means a later change of --bbox is a "
                        "local reconvert instead of a re-download")
    p.add_argument("--compression", default="zstd",
                   choices=("zstd", "snappy", "gzip", "brotli", "none"))
    p.add_argument("--chunk-rows", type=int, default=2_000_000,
                   help="CSV rows per chunk (default: %(default)s)")
    p.add_argument("--workers", type=int, default=3,
                   help="concurrent days; keep modest, NOAA throttles "
                        "(default: %(default)s)")
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--backoff", type=float, default=5.0, help="seconds, doubling")
    p.add_argument("--min-free-gb", type=float, default=15.0,
                   help="abort when free disk drops below this "
                        "(default: %(default)s)")
    p.add_argument("--dry-run", action="store_true",
                   help="probe sizes and report, download nothing")
    args = p.parse_args()

    if args.mode == "raw" and (args.bbox or args.vessel_types or args.mmsi_file):
        sys.exit("--bbox/--vessel-types/--mmsi-file require --mode parquet")
    if args.compression == "none":
        args.compression = None

    dates = resolve_dates(args)
    os.makedirs(args.out, exist_ok=True)

    log(f"{len(dates)} day(s): {dates[0]} .. {dates[-1]}")
    log(f"mode={args.mode}  out={os.path.abspath(args.out)}  "
        f"free={free_gb(args.out):.1f} GB")
    if args.bbox:
        log(f"bbox: lon {args.bbox[0]}..{args.bbox[2]}  "
            f"lat {args.bbox[1]}..{args.bbox[3]}")

    if args.dry_run:
        total = missing = 0
        sample = dates if len(dates) <= 40 else dates[::max(1, len(dates) // 40)]
        log(f"probing {len(sample)} of {len(dates)} days ...")
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            for d, (code, size) in zip(sample, ex.map(lambda x: head(url_for(x)),
                                                      sample)):
                if code == 404:
                    missing += 1
                    log(f"  -- {d}  404")
                elif size:
                    total += size
        seen = len(sample) - missing
        if seen:
            est = total / seen * (len(dates) - missing * len(dates) / len(sample))
            log(f"mean day {human(total / seen)}; "
                f"estimated total for {len(dates)} days: {human(est)}")
        if missing:
            log(f"{missing}/{len(sample)} sampled days are not published (404)")
        log("dry run only, nothing downloaded")
        return 0

    manifest = Manifest(os.path.join(args.out, "manifest.jsonl"))
    todo = [d for d in dates if manifest.status(d) not in ("ok", "missing", "empty")]
    log(f"{len(dates) - len(todo)} already done, {len(todo)} to fetch")
    if not todo:
        return 0

    stop = threading.Event()
    t0 = time.time()
    counts: dict[str, int] = {}
    total_bytes = 0

    try:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(handle_day, d, args, manifest, stop): d
                       for d in todo}
            for i, fut in enumerate(cf.as_completed(futures), 1):
                r = fut.result()
                counts[r["status"]] = counts.get(r["status"], 0) + 1
                total_bytes += r.get("bytes", 0)
                if i % 25 == 0 or i == len(todo):
                    rate = i / max(time.time() - t0, 1e-9)
                    left = (len(todo) - i) / rate if rate else 0
                    log(f"progress {i}/{len(todo)}  {human(total_bytes)} on disk  "
                        f"eta {dt.timedelta(seconds=int(left))}")
    except KeyboardInterrupt:
        stop.set()
        log("interrupted; rerun the same command to resume")
        return 130

    log(f"done in {dt.timedelta(seconds=int(time.time() - t0))}: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    log(f"wrote {human(total_bytes)} to {os.path.abspath(args.out)}")
    if counts.get("failed"):
        log("some days failed; rerun the same command to retry just those")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
