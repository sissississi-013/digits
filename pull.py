#!/usr/bin/env python3
"""Resumable, disconnect-tolerant puller for the WC14 flash drive.

The drive drops off the USB bus under sustained read. This copies file-by-file,
verifies size, throttles to reduce stress, and waits for remount after a drop.
Safe to re-run: already-copied, size-matched files are skipped.
"""
import json, os, shutil, sys, time

MOUNT = "/Volumes/WC14"
SRC   = f"{MOUNT}/WORLD_CONTEXT_EXPLORER_V3"
DST   = "/Users/sissi/wc-forge/data"
LOG   = "/Users/sissi/wc-forge/notes/pull.log"

BLOCK       = 1 << 20   # 1 MiB reads
PAUSE_EVERY = 48        # after this many MiB, pause briefly
PAUSE_SECS  = 0.35      # let the controller breathe
WAIT_MAX    = 1800      # seconds to wait for a remount before giving up


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def mounted():
    return os.path.isdir(SRC)


def wait_for_mount():
    if mounted():
        return True
    log("!! drive gone - waiting for remount (reseat the USB drive)")
    t0 = time.time()
    while time.time() - t0 < WAIT_MAX:
        time.sleep(5)
        if mounted():
            log(f"++ drive back after {time.time()-t0:.0f}s")
            time.sleep(2)
            return True
    log("!! gave up waiting for remount")
    return False


def copy_one(rel, expect=None, tries=6):
    s, d = f"{SRC}/{rel}", f"{DST}/{rel}"
    if os.path.exists(d) and expect is not None and os.path.getsize(d) == expect:
        return "skip"
    if os.path.exists(d) and expect is None and os.path.getsize(d) > 0:
        return "skip"
    os.makedirs(os.path.dirname(d), exist_ok=True)
    for attempt in range(1, tries + 1):
        if not wait_for_mount():
            return "nomount"
        tmp = d + ".part"
        try:
            n = 0
            with open(s, "rb") as fi, open(tmp, "wb") as fo:
                while True:
                    b = fi.read(BLOCK)
                    if not b:
                        break
                    fo.write(b)
                    n += 1
                    if n % PAUSE_EVERY == 0:
                        fo.flush()
                        time.sleep(PAUSE_SECS)
            got = os.path.getsize(tmp)
            if expect is not None and got != expect:
                raise IOError(f"size {got} != expected {expect}")
            os.replace(tmp, d)
            return "ok"
        except (OSError, IOError) as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            log(f"   retry {attempt}/{tries} {rel}: {e}")
            time.sleep(3)
    return "fail"


def main():
    os.makedirs(DST, exist_ok=True)
    clips = [json.loads(l) for l in open(f"{DST}/meta/clips.jsonl")]
    prevs = [json.loads(l) for l in open(f"{DST}/meta/ui_previews.jsonl")]

    targets = []  # (relpath, expected_size_or_None)
    # tier 1: tiny + high value
    for c in clips:
        targets.append((c["imu_path"], None))
    for c in clips:
        targets.append((c["thumbnail_path"], None))
    for p in prevs:
        targets.append((p["relative_path"], p["bytes"]))
    for rel in ["DATA_CARD.md", "README.md", "TERMS_OF_USE.md", "VERSION",
                "pyproject.toml", "examples/inspect_dataset.py",
                "examples/use_calibration.py", "examples/make_split.py",
                "examples/export_metadata.py"]:
        targets.append((rel, None))

    tier = sys.argv[1] if len(sys.argv) > 1 else "1"
    if tier == "2":  # full 1080p video, biggest and most fragile
        targets = [(c["relative_path"], c["bytes"]) for c in clips]

    tot = len(targets)
    log(f"=== pull tier {tier}: {tot} files ===")
    counts = {}
    t0 = time.time()
    for i, (rel, exp) in enumerate(targets, 1):
        r = copy_one(rel, exp)
        counts[r] = counts.get(r, 0) + 1
        if r in ("fail", "nomount"):
            log(f"[{i}/{tot}] {r.upper()} {rel}")
        if i % 50 == 0 or i == tot:
            log(f"[{i}/{tot}] {counts} elapsed={time.time()-t0:.0f}s")
        if r == "nomount":
            log("aborting: drive unavailable")
            break
    log(f"=== done tier {tier}: {counts} in {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
