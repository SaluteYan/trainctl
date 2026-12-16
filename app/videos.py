"""Index exported videos without moving video bytes during routine synchronization."""
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re

from worker import VIDEO_SUFFIXES, read_json, video_stat, video_location


def is_export(row):
    return bool((row.get("links") or {}).get("video") or
                re.search(r"vid|record|render", row.get("job_name") or "", re.I))


def job_window(row):
    try:
        start, end = (datetime.fromisoformat(row[key]).timestamp()
                      for key in ("actual_started_at", "actual_ended_at"))
        return start, end + 1  # Slurm timestamps have second precision.
    except (KeyError, ValueError, TypeError):
        return None


def export_dirs(row, roots):
    """Only search explicit output folders under registered project logs."""
    path = Path(row.get("remote_directory") or "")
    if ".." in path.parts or not any(root in path.parents for root in roots):
        return []
    return [path, path / "out", path / "videos", path / "out/videos"]


def index(state, jobs, reports):
    from journal import combine, external_records

    roots = set()
    for profile in (state / "projects").glob("*/project.json"):
        config = read_json(profile)
        origin = config.get("shared_origin")
        if origin:
            store = Path(config["hosts"][origin]["storage"])
            if store.name == "trainctl" and "logs" in store.parts:
                roots.add(store.parent)

    candidates = {}
    for run, entries in reports.items():
        for entry in entries:
            for source in entry.get("videos", []):
                candidates.setdefault(Path(source), set()).add(run)

    exports = []
    runs = [read_json(p) for p in (state / "mirrored-runs").glob("*/*.json")]
    runs.extend(read_json(p) for p in (state / "projects").glob("*/runs/*/run.json"))
    external = external_records(state, state / "projects", runs, jobs)
    for row in combine(state, external, include_videos=False):
        window = job_window(row)
        if not is_export(row) or not window:
            continue
        dirs = export_dirs(row, roots)
        exports.append((row, window, dirs))
        for folder in dirs:
            try:
                video_location(folder)
                for path in folder.iterdir():
                    if path.suffix.lower() in VIDEO_SUFFIXES:
                        candidates.setdefault(path, set())
            except (ValueError, OSError, RuntimeError):
                continue

    found = {}
    for path, parents in sorted(candidates.items()):
        try:
            stat = video_stat(path)
        except (ValueError, OSError, RuntimeError):
            continue
        matches = []
        for row, (start, end), dirs in exports:
            linked = set(row["links"].get("video", []))
            if parents and linked and not parents.intersection(linked):
                continue
            if (dirs and path.parent not in dirs) or (not dirs and not parents.intersection(linked)):
                continue
            if start <= stat.st_mtime < end:
                matches.append(row)
        owner = matches[0] if len(matches) == 1 else None
        if not owner and len(parents) != 1:
            continue
        stamp = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        key = sha256(stamp.encode()).hexdigest()[:20]
        item = dict(source=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    path=f"video-exports/{key}/{path.name}", media=True, light=False)
        if owner:
            item.update(export=owner["id"], submitted_at=owner["submitted_at"])
        if len(parents) == 1:
            item["training"] = next(iter(parents))
        found[key] = item
    return found


def attach(state, rows):
    """Show the same version on the export and its source training, with one cache."""
    by_id = {row["id"]: row for row in rows}
    videos = read_json(state / "linked-videos.json") or {}
    for item in videos.values():
        owner = by_id.get(item.get("export"))
        if owner and owner.get("submitted_at") != item.get("submitted_at"):
            owner = None
        tracked = by_id.get(item.get("training"))
        if owner is None and tracked is None:
            continue
        cache = owner or tracked
        video = dict(item, cache_id=cache["id"], cache_project=cache["project"])
        ids = {cache["id"]}
        if tracked:
            ids.add(tracked["id"])
        if owner and not tracked:
            ids.update(owner["links"].get("video", []))
        for ident in ids:
            if ident in by_id:
                by_id[ident].setdefault("linked_videos", []).append(video)
    for row in rows:
        if not row.get("external") or not is_export(row) or row.get("linked_videos"):
            continue
        folder = row.get("remote_directory")
        if not folder or not job_window(row):
            continue
        newer = [other for other in rows if other.get("external") and is_export(other)
                 and other.get("remote_directory") == folder and other.get("linked_videos")
                 and job_window(other) and job_window(other)[0] >= job_window(row)[1]]
        if newer:
            latest = max(newer, key=job_window)
            row["newer_export"] = {k: latest.get(k) for k in ("id", "project", "job_id", "title")}


def cache_path(state, item):
    return (state / "projects" / item["cache_project"] / "runs" / item["cache_id"]
            / "files" / item["path"])
