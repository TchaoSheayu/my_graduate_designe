"""Stream the original ZIP. Output only venue-level diagnostics to a private folder."""
import argparse
import csv
import hashlib
from datetime import datetime, timedelta
from itertools import groupby
from zipfile import ZipFile
from pathlib import Path


def summarize(venue, country, stamps):
    slots = {(t.date(), t.hour * 2 + t.minute // 30) for t in stamps}
    days = sorted({d for d, _ in slots})
    span = (days[-1] - days[0]).days + 1 if days else 0
    runs = groupby(enumerate(days), lambda pair: pair[1].toordinal() - pair[0])
    longest = max((len(list(group)) for _, group in runs), default=0)
    counts = [0] * 48
    for t in stamps:
        counts[t.hour * 2 + t.minute // 30] += 1
    row = dict(venue_id=venue.decode(), country=country.decode(), valid=len(stamps),
               first=days[0] if days else "", last=days[-1] if days else "",
               span=span, active=len(days), gaps=span-len(days), longest=longest,
               occupied=len(slots), possible=48*span,
               empty_ratio=round(1-len(slots)/(48*span), 6) if span else "",
               breakfast=sum(counts[12:20]), lunch=sum(counts[20:30]),
               dinner=sum(counts[30:44]), outside=sum(counts[:12]+counts[44:]))
    assert sum(counts) == len(stamps)
    return row


def screen(path, output):
    with path.open("rb") as stream:
        print("SHA256", hashlib.file_digest(stream, "sha256").hexdigest())
    venues = {}
    with ZipFile(path) as archive:
        for line in archive.open("dataset_TIST2015_POIs.txt"):
            venue, _, _, category, country = line.rstrip(b"\r\n").split(b"\t")
            if category == b"College Cafeteria":
                if venue in venues:
                    raise ValueError("duplicate venue")
                venues[venue] = (country, [])
        matched = invalid = duplicates = malformed = 0
        seen = set()
        for total, line in enumerate(archive.open("dataset_TIST2015_Checkins.txt"), 1):
            fields = line.rstrip(b"\r\n").split(b"\t")
            if len(fields) != 4:
                malformed += 1
                continue
            user, venue, utc, offset = fields
            if venue not in venues:
                continue
            matched += 1
            try:
                minutes = int(offset)
                if not user or not -720 <= minutes <= 840:
                    raise ValueError
                local = datetime.strptime(utc.decode(), "%a %b %d %H:%M:%S +0000 %Y")
                local += timedelta(minutes=minutes)
            except ValueError:
                invalid += 1
                continue
            # Exact duplicate check in RAM only. Never write users or timestamps.
            key = tuple(fields)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            venues[venue][1].append(local)
    rows = [summarize(v, *data) for v, data in venues.items()]
    assert sum(r["valid"] for r in rows) == matched-invalid-duplicates
    print("total malformed venues matched invalid duplicates", total, malformed,
          len(rows), matched, invalid, duplicates)
    with output.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: -r["valid"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("private_output", type=Path)
    args = parser.parse_args()
    screen(args.archive, args.private_output)
