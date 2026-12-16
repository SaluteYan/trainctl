"""Read-only local overview and small training charts generated from the archive."""

import html
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from worker import in_shared, read_json


METRICS = {"ep_goal_sr_pct": "训练达标率 (%)", "ep_drop_pct": "掉落率 (%)", "pos_err_m": "位置误差 (m)"}


def escape(value):
    return html.escape(str(value if value is not None else "—"))


def save(path, output):
    if not path.is_file() or path.read_text(encoding="utf-8") != output:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = type(path)(file.name)
            try:
                if in_shared(path):
                    import os
                    os.fchmod(file.fileno(), 0o660)
                file.write(output)
                file.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def curves(folder):
    rows = []
    path = next((item for item in sorted((folder / "files").rglob("metrics.jsonl")) if item.is_file()), None)
    if path is None:
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and type(row.get("iter")) is int:
                rows.append(row)
    figures = []
    for key, label in METRICS.items():
        values = [(row["iter"] + 1, row[key]) for row in rows
                  if type(row.get(key)) in (int, float) and math.isfinite(row[key])]
        if not values:
            continue
        low, high = min(v for _, v in values), max(v for _, v in values)
        if low == high:
            padding = abs(low) * 0.05 or 0.05
            low, high = low - padding, high + padding
        first, last = values[0][0], values[-1][0]
        y0 = len(figures) * 154
        points = [(76 + 610 * (i - first) / max(1, last - first),
                   y0 + 106 - 76 * (v - low) / (high - low)) for i, v in values]
        dots = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        x, y = points[-1]
        figures.append(
            f'<g font-family="sans-serif" fill="#203229"><text x="20" y="{y0 + 18}">{escape(label)}</text>'
            f'<path d="M76 {y0+30}V{y0+106}H686" stroke="#a9bbb2" fill="none"/>'
            f'<text x="21" y="{y0+34}" font-size="11">{high:.3g}</text>'
            f'<text x="21" y="{y0+107}" font-size="11">{low:.3g}</text>'
            f'<text x="76" y="{y0+123}" font-size="11">第 {first} 轮</text>'
            f'<text x="686" y="{y0+123}" text-anchor="end" font-size="11">第 {last} 轮</text>'
            f'<polyline points="{dots}" stroke="#08735c" stroke-width="2" fill="none"/>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#08735c"/></g>'
        )
    if figures:
        height = len(figures) * 154
        save(folder / "curves.svg", '<svg xmlns="http://www.w3.org/2000/svg" '
             f'viewBox="0 0 710 {height}" width="710" height="{height}"><rect width="710" height="{height}" '
             'fill="#fff"/>' + "".join(figures) + "</svg>\n")


def time_series(folder):
    """Keep a bounded preview. Full-resolution data stays in the archive."""
    paths = [folder / "files/training/metrics.jsonl", folder / "files/metrics.jsonl"]
    source = next((p for p in paths if p.is_file()), None)
    if source is None:
        return []
    preview = []
    keys = (*METRICS, "mean_step_rew", "rot_err_rad", "fps")
    try:
        with source.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or type(row.get("iter")) is not int:
                    continue
                point = [row["iter"] + 1]
                for key in keys:
                    v = row.get(key)
                    point.append(v if type(v) in (int, float) and math.isfinite(v) else None)
                preview.append(point)
    except OSError:
        return []
    if len(preview) > 5000:
        stride = math.ceil(len(preview) / 5000)
        preview = preview[:-1:stride] + [preview[-1]]
    return preview


def overview_record(state, record):
    folder = state / "projects" / record["project"] / "runs" / record["id"]
    path = folder / "files"
    local_files = set()
    artifacts = {item["path"]: {"name": item["path"], "size": item.get("bytes")}
                 for item in record.get("artifacts", [])}
    for local in sorted(path.rglob("*")):
        if local.name.startswith(".import-") or not local.is_file() or local.is_symlink():
            continue
        relative = local.relative_to(path)
        if "__pycache__" in relative.parts or relative.suffix in {".pyc", ".so"}:
            continue
        try:
            stat = local.stat()
            size = stat.st_size
            local_files.add((stat.st_dev, stat.st_ino))
        except OSError:
            continue
        name = relative.as_posix()
        artifacts[name] = {"name": name, "size": size, "local": True}
    from videos import cache_path, is_export
    for item in record.get("linked_videos", []):
        name = item["path"]
        cached = cache_path(state, item)
        source = item["source"]
        try:
            stat = cached.stat()
            local = cached.is_file() and not cached.is_symlink() and stat.st_size == item["bytes"]
            if local and (stat.st_dev, stat.st_ino) in local_files:
                continue
        except OSError:
            local = False
        artifacts[name] = {"name": name, "size": item["bytes"], "local": local, "source": source,
                           "location": cached.relative_to(state).as_posix(), "absolute": str(cached)}
    fields = ("newer_export", "title", "situation", "task", "action", "result", "verdict", "notes", "branch",
              "repository", "links", "related", "targets", "evidence", "evaluations", "external",
              "generated_result", "reports", "baseline_summary", "history", "heads", "conflict", "manual_fields", "mirrored", "stdout",
              "id", "project", "status", "purpose", "changes", "host", "actual_started_at",
              "actual_ended_at", "commit", "remote_directory", "parameters", "completed_rounds",
              "metrics", "reason", "exit_code", "job_id", "slurm_state", "slurm_detail", "submitted_at")
    return {
        **{key: record.get(key) for key in fields},
        "gpu": ", ".join(str(g["index"]) for g in record.get("gpus", [])),
        "series": time_series(folder),
        "summary": (folder / "summary.md").is_file(),
        "chart": (folder / "curves.svg").is_file(),
        "is_export": is_export(record),
        "artifact_root": str(path),
        "artifacts": list(artifacts.values()),
    }


def write_page(state, name, projects, runs, template, index):
    page = state / f"overview-{name}.html"
    data = {"project": name, "projects": projects, "runs": runs, "index": index}
    if state == (Path.home() / ".local/share/trainctl").resolve():
        from dashboard import ORIGIN
        data["dashboard"] = ORIGIN + "/" + page.name
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    save(page, template.replace("<!--TRAINCTL_DATA-->", payload))
    return page


def firefox_folder(state):
    """Snap Firefox cannot traverse ~/.local/share or sibling portal grants."""
    base = Path.home() / "snap/firefox/common"
    if (state == (Path.home() / ".local/share/trainctl").resolve()
            and base.is_dir() and Path("/snap/bin/firefox").exists()):
        return base / "Trainctl"
    return None


def publish_firefox(state, destination, projects, runs):
    """Publish only the overview and its actual local targets, never plans or config."""
    from uuid import uuid4
    import fcntl
    import os

    destination.mkdir(mode=0o700, exist_ok=True)
    if (destination.is_symlink() or destination.stat().st_uid != os.getuid()
            or destination.stat().st_mode & 0o077):
        raise ValueError("Firefox overview folder must be private")
    with (state / ".firefox-view.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wanted = set()
        for run in runs:
            folder = Path("projects") / run["project"] / "runs" / run["id"]
            wanted.update(folder / name for name in ("run.json", "summary.md", "curves.svg"))
            for item in run["artifacts"]:
                relative = folder / "files" / item["name"]
                # A linked video is published once, from the owning record.
                if item.get("local") and item.get("location", str(relative)) == str(relative):
                    wanted.add(relative)
        pages = [Path(f"overview-{name}.html") for name in ["all", *projects]]
        # Both locations are on the same filesystem. Refresh links even if
        # the archive writer replaced an existing filename with a new inode.
        index = state / ".firefox-view.json"
        previous = read_json(index) or {}
        published = {}
        for rel in [*sorted(wanted), *pages]:
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Invalid overview link")
            src, dst = state / rel, destination / rel
            if src.resolve() != src or not src.is_file():
                continue
            if dst.parent.resolve() != dst.parent or dst.is_symlink():
                raise ValueError("Invalid Firefox overview directory")
            dst.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            if not dst.exists() or not dst.samefile(src):
                tmp = dst.with_name(".trainctl-" + uuid4().hex)
                try:
                    os.link(src, tmp, follow_symlinks=False)
                    tmp.replace(dst)
                finally:
                    tmp.unlink(missing_ok=True)
            published[str(rel)] = dst.stat().st_ino
        for key in previous.keys() - published.keys():
            path = destination / key
            if (not Path(key).is_absolute() and ".." not in Path(key).parts and path.resolve() == path
                    and path.is_file() and path.stat().st_ino == previous[key]):
                path.unlink()
        if published != previous:
            save(index, json.dumps(published, ensure_ascii=False, sort_keys=True))


def render(state, active, entry, records):
    return render_pages(state, active, records, entry=entry)


def refresh(state, active, rows):
    if state == (Path.home() / ".local/share/trainctl").resolve() and not in_shared(state):
        from videos import cache_local_exports
        cache_local_exports(state, active, rows)
    render_pages(state, active, rows, include_projects=True)


def render_pages(state, active, rows, *, entry=None, include_projects=False):
    if in_shared(state):
        import os
        old_umask = os.umask(0o007)
        try:
            state.mkdir(mode=0o770, parents=True, exist_ok=True)
        finally:
            os.umask(old_umask)
    else:
        state.mkdir(parents=True, exist_ok=True)
    projects = [read_json(path)["id"] for path in sorted(active.glob("*/project.json"))]
    if any(row["project"] == "inbox" for row in rows):
        projects.append("inbox")
    runs = [overview_record(state, row) for row in rows]
    template = Path(__file__).with_name("overview.html").read_text(encoding="utf-8")
    index = [{k: r[k] for k in ("id", "title", "job_id", "project")} for r in runs]
    page = write_page(state, entry["id"] if entry else "all", projects, runs, template, index)
    if include_projects:
        for project in projects:
            write_page(state, project, projects, [r for r in runs if r["project"] == project], template, index)
    if include_projects and (destination := firefox_folder(state)) is not None:
        publish_firefox(state, destination, projects, runs)
    return page
