import argparse
import hashlib
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import photo_time_gps as fix


class ApplyLogLockingTests(unittest.TestCase):
    def make_fixture(self, root, names):
        folder = root / "photos"
        folder.mkdir()
        backup = root / "backup"
        (backup / "bytes").mkdir(parents=True)
        records = []
        for name in names:
            original = folder / name
            data = f"HEADER-{name}".encode() + b"raw" * 20
            original.write_bytes(data)
            records.append(
                {
                    "original": name,
                    "stage": f".stage-{name}",
                    "target": name,
                    "correct_time": True,
                    "corrected": "2030-07-10T01:00:00-05:00",
                    "gps": None,
                    "gps_reason": "No track.",
                    "metadata": {},
                    "backup": {
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "mode": original.stat().st_mode,
                    },
                }
            )
        fix.save(
            backup / "manifest.json",
            {
                "ready": True,
                "folder": str(folder),
                "run_id": "run",
                "filesystem_dates_prepared": True,
                "records": records,
            },
        )
        return folder, backup

    def test_concurrent_apply_serializes_exiftool_log_writes(self):
        names = [f"DSC{i:04d}.ARW" for i in range(1, 5)]
        with tempfile.TemporaryDirectory() as directory:
            folder, backup = self.make_fixture(Path(directory).resolve(), names)
            real_open = Path.open
            state_lock = threading.Lock()
            active = 0
            max_active = 0
            overlap_seen = threading.Event()
            first_entered = threading.Event()

            class ChunkedLogWriter:
                def __init__(self, handle):
                    self._handle = handle

                def __enter__(self):
                    nonlocal active, max_active
                    with state_lock:
                        active += 1
                        max_active = max(max_active, active)
                        if active >= 2:
                            overlap_seen.set()
                    first_entered.set()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    nonlocal active
                    try:
                        return self._handle.__exit__(exc_type, exc, tb)
                    finally:
                        with state_lock:
                            active -= 1

                def write(self, data):
                    head, sep, rest = data.partition("\n")
                    self._handle.write(head + sep)
                    self._handle.flush()
                    if first_entered.is_set() and not overlap_seen.is_set():
                        overlap_seen.wait(timeout=0.05)
                    self._handle.write(rest)
                    self._handle.flush()
                    return len(data)

            def wrapped_open(path_self, mode="r", *args, **kwargs):
                handle = real_open(path_self, mode, *args, **kwargs)
                if path_self == backup / "exiftool.log" and "a" in mode:
                    return ChunkedLogWriter(handle)
                return handle

            def fake_run(cmd, **kwargs):
                original = Path(cmd[-1])
                stage = folder / f".stage-{original.name}"
                stage.write_bytes(original.read_bytes())
                stdout = f"1 image files updated for {original.name}\n"
                stderr = (
                    f"Warning: detail-a {original.name}\n"
                    f"Warning: detail-b {original.name}\n"
                )
                return fix.subprocess.CompletedProcess(cmd, 0, stdout, stderr)

            args = argparse.Namespace(backup=backup, workers=4)
            with (
                patch.object(Path, "open", wrapped_open),
                patch.object(fix.subprocess, "run", side_effect=fake_run),
                patch.object(fix, "exif", return_value=[{}]),
                patch.object(fix, "check_metadata"),
                patch.object(fix, "reconstructed"),
            ):
                fix.apply(args)

            self.assertEqual(
                max_active,
                1,
                f"Expected serialized writes, saw max_active={max_active}",
            )
            self.assertFalse(overlap_seen.is_set())

            log_text = (backup / "exiftool.log").read_text()
            blocks = [block for block in log_text.split("\n\n") if block.strip()]
            self.assertEqual(len(blocks), len(names))
            seen = set()
            for block in blocks:
                match = re.match(
                    r"^\S+ file=(DSC\d{4}\.ARW) returncode=0\n"
                    r"1 image files updated for (DSC\d{4}\.ARW)\n"
                    r"Warning: detail-a (DSC\d{4}\.ARW)\n"
                    r"Warning: detail-b (DSC\d{4}\.ARW)$",
                    block,
                )
                self.assertIsNotNone(
                    match, f"Corrupted or interleaved block: {block!r}"
                )
                self.assertEqual(len(set(match.groups())), 1)
                seen.add(match.group(1))
            self.assertEqual(seen, set(names))

    def test_concurrent_apply_preserves_failure_log_entries(self):
        names = ["DSC0001.ARW", "DSC0002.ARW"]
        with tempfile.TemporaryDirectory() as directory:
            folder, backup = self.make_fixture(Path(directory).resolve(), names)
            both_started = threading.Barrier(2, timeout=2.0)

            def fake_run(cmd, **kwargs):
                original = Path(cmd[-1])
                both_started.wait()
                if original.name == "DSC0002.ARW":
                    return fix.subprocess.CompletedProcess(
                        cmd,
                        1,
                        "0 image files updated\n",
                        f"Error: simulated failure - {original.name}\n",
                    )
                (folder / f".stage-{original.name}").write_bytes(original.read_bytes())
                return fix.subprocess.CompletedProcess(
                    cmd,
                    0,
                    f"1 image files updated for {original.name}\n",
                    "",
                )

            args = argparse.Namespace(backup=backup, workers=2)
            with (
                patch.object(fix.subprocess, "run", side_effect=fake_run),
                patch.object(fix, "exif", return_value=[{}]),
                patch.object(fix, "check_metadata"),
                patch.object(fix, "reconstructed"),
                self.assertRaisesRegex(ValueError, "ExifTool failed"),
            ):
                fix.apply(args)

            log_text = (backup / "exiftool.log").read_text()
            blocks = [block for block in log_text.split("\n\n") if block.strip()]
            self.assertEqual(len(blocks), 2)
            self.assertTrue(
                any(
                    "file=DSC0001.ARW returncode=0\n"
                    "1 image files updated for DSC0001.ARW" in block
                    for block in blocks
                )
            )
            self.assertTrue(
                any(
                    "file=DSC0002.ARW returncode=1\n0 image files updated\n"
                    "Error: simulated failure - DSC0002.ARW" in block
                    for block in blocks
                )
            )


if __name__ == "__main__":
    unittest.main()
