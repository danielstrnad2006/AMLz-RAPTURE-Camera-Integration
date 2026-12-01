"""
postprocess.py - after a print: a picture recording (recording.py) and the AMCF job folder (the sliced 3MF,
camera_sync_<time>.csv = the A axis angle every 2 ms, events.csv) -> for each area one picture per layer
from each camera, and a timelapse of the area (MP4, one frame per layer).

The GUI: app.py > Post-processing. Without it:
    python postprocess.py recordings/<start>                    what was found; the areas
    python postprocess.py recordings/<start> --job-areas        also make the areas from the job's islands
    python postprocess.py recordings/<start> --area "<name>"    extract that area (+ timelapse); --all: every area

Inputs, found in the recording folder and its subfolders (copy the AMCF job folder into the recording):
    index.csv + the pictures    recording.py
    camera_sync_<time>.csv      plc_time_ms, a_position_centideg (not wrapped at 360), z_position_um. The
                                PLC's ms are put on the AMCF PC's clock with events.csv next to it: the log
                                was opened ("Detailed logging: camera_sync to ...<file>") at its first row and
                                closed ("camera_sync file closed") at its last. Of several, the one overlapping
                                the recording most. Any CSV with a time and an angle column works too
                                (recording.load_angles).
    <job>.3mf                   the sliced job: its first layer, the areas from its melted islands
Settings: postprocess.json in the recording folder (the window writes it), defaults below / in recording.py:
    sign, zero      plate rotation = sign * (A - zero). The cameras turn with the A axis: sign -1; zero = the A
                    angle at which the views' machine frame and the 3MF's frame agree (recording.ANGLE_ZERO)
    delay           per camera, s: its frame times minus the angle log's time of the same moment (the two
                    PCs' clock difference + how long before its arrival the frame was exposed;
                    recording.THERMAL_DELAY / OPTICAL_DELAY)
    wedges          per camera (from, to) deg, counter-clockwise from +x' in the machine frame (where the cameras
                    are): where its pictures are best. Default: WEDGE deg each side of the picture centre.
    fps             of the timelapses
Layers: the plate turns once per layer, so a layer of an area = one pass of the area under the cameras (the
pictures while the area's centre is less than 180 deg from the middle of the two wedges). For each layer and
camera one picture is chosen; preferred in this order: it shows the whole area, the plate stood still (slower
than SHARP deg/s), the area's centre is in the camera's wedge, the area nearest the wedge's middle. Standing
still comes before the wedge: the optical camera's rolling shutter (2048x1536 read at ~2.5 frames/s) stretches
a part passing at 30 deg/s by ~9 mm (2026-11-30); the thermal camera's moving pictures are fine. A broken
thermal frame (median GLITCH deg C off its neighbours') is replaced by the layer's next best. The two
cameras' pictures of a layer may come from different pairs.
Output, recordings/<start>/areas/<area>/ (an area as in area_history.py, so its history views work):
    area.json, history.csv (one row per layer), <time>_thermal.npy, <time>_optical.png
    layers.csv      per layer: z, which frame of each camera, when, its rotation and plate speed, in the wedge
    timelapse.mp4   one frame per layer, thermal (one colour scale for all layers) | optical
"""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from matplotlib.path import Path as Outline

import dual_camera
import recording
from area_history import area_grid, entry, load_areas, load_history, new_area, picture_outline, record
from dual_camera import FramePair, placeholder, turn

SHARP = 2.0          # deg/s: the plate slower than this = standing still, a sharp picture
GLITCH = 20.0        # deg C: a thermal frame whose median is this far from its neighbours' is broken (2026-11-30:
                     # single frames reading 89 to 121 C all over, between normal ones; the camera's flag?)
WEDGE = 20.0         # deg each side of the picture centre's direction: the default wedges
FPS = 5.0            # timelapse frames (layers) per second
PANEL = 600          # px, the larger side of each timelapse panel
CAMERAS = ("thermal", "optical")
LAYER_COLUMNS = ("layer", "stem", "z_mm") + tuple(
    f"{c}_{k}" for c in CAMERAS for k in ("frame", "time", "rotation_deg", "speed_deg_s", "in_wedge"))


def find_inputs(folder):
    """The angle log and the job in the recording `folder` or its subfolders: {"angles": the camera_sync CSV
    overlapping the recording most (else any other camera_sync CSV, else None), "job": the newest .3mf or None}."""
    folder = Path(folder)
    jobs = sorted(folder.rglob("*.3mf"), key=lambda p: p.stat().st_mtime)
    logs = sorted(folder.rglob("camera_sync_*.csv"))
    angles = None
    if logs:
        rows = recording.load_index(folder)
        times = [r["timestamp"] for r in rows]
        start, end = (min(times), max(times)) if times else (0, 0)

        def overlap(path):               # from the time in the name and the file's last change (when it closed)
            try:
                opened = datetime.strptime(path.stem.removeprefix("camera_sync_"), "%Y-%m-%d_%H-%M-%S").timestamp()
            except ValueError:
                return 0
            return min(end, path.stat().st_mtime) - max(start, opened)
        angles = max(logs, key=overlap)
    return {"angles": angles, "job": jobs[-1] if jobs else None}


def load_log(path):
    """An angle log: (times unix s on the AMCF PC's clock, A angle deg not wrapped at 360, z mm or None).
    camera_sync_*.csv of AMCF, or any CSV with a time and an angle column (recording.load_angles)."""
    path = Path(path)
    with path.open("rb") as f:
        names = f.readline().decode("utf-8-sig").strip().split(",")
        body = f.read()
    if "plc_time_ms" not in names:
        times, angles = recording.load_angles(path)
        return times, angles, None
    body = body[:body.rfind(b"\n") + 1].replace(b"\r", b"")          # without a last line cut short
    data = np.array(body.replace(b"\n", b",").split(b",")[:-1], np.int64).reshape(-1, len(names))
    plc = data[:, names.index("plc_time_ms")] / 1000
    return (plc_clock(path, plc), data[:, names.index("a_position_centideg")] / 100,
            data[:, names.index("z_position_um")] / 1000 if "z_position_um" in names else None)


def plc_clock(path, plc):
    """PLC seconds `plc` of the log `path` as the AMCF PC's unix time: by events.csv next to it (the log was
    opened at its first row, closed at its last); else by the time in the file name (1 s)."""
    opened = closed = None
    events = path.parent / "events.csv"
    if events.exists():
        with events.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                message = row.get("message") or ""
                if opened is None and "camera_sync to" in message and message.replace("/", "\\").endswith("\\" + path.name):
                    opened = datetime.fromisoformat(row["time"]).timestamp()
                elif opened is not None and "camera_sync file closed" in message:
                    closed = datetime.fromisoformat(row["time"]).timestamp()
                    break
    if opened is None:
        print(f"{path.name}: no events.csv with its opening next to it; the time in its name is used (to 1 s)")
        opened = datetime.strptime(path.stem.removeprefix("camera_sync_"), "%Y-%m-%d_%H-%M-%S").timestamp()
    if closed is None or plc[-1] <= plc[0]:
        return opened + (plc - plc[0])
    return opened + (plc - plc[0]) * (closed - opened) / (plc[-1] - plc[0])      # the two clocks' rates too


def default_wedge(camera):
    """WEDGE deg each side of the direction of the camera's picture centre, (from, to) deg."""
    x, y = getattr(dual_camera, f"{camera.upper()}_VIEW").center
    mid = math.degrees(math.atan2(y, x)) % 360
    return [round((mid - WEDGE) % 360, 1), round((mid + WEDGE) % 360, 1)]


def load_settings(folder):
    """The settings of the recording `folder` (postprocess.json), missing ones from the defaults; the input
    files found there where none are set (or the set ones are gone)."""
    folder = Path(folder).resolve()
    path = folder / "postprocess.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    s = {"sign": recording.ANGLE_SIGN, "zero": recording.ANGLE_ZERO,
         "delay": {"thermal": recording.THERMAL_DELAY, "optical": recording.OPTICAL_DELAY},
         "wedges": {c: default_wedge(c) for c in CAMERAS}, "fps": FPS, "angles": None, "job": None}
    for key, value in stored.items():
        s[key] = {**s[key], **value} if isinstance(s.get(key), dict) else value
    found = None
    for key in ("angles", "job"):                                   # absolute here; stored relative where it can
        if s[key] and (folder / s[key]).exists():
            s[key] = str(folder / s[key])
        else:
            found = found or find_inputs(folder)
            s[key] = str(found[key]) if found[key] else None
    return s


def save_settings(folder, s):
    folder = Path(folder)
    stored = dict(s)
    for key in ("angles", "job"):
        if stored[key]:
            path = Path(stored[key]).resolve()
            stored[key] = str(path.relative_to(folder.resolve())) if path.is_relative_to(folder.resolve()) else str(path)
    (folder / "postprocess.json").write_text(json.dumps(stored, indent=2), encoding="utf-8")


def picture_shape(folder, rows, camera):
    """(height, width) of the camera's recorded pictures (from the first file's header), None without any."""
    name = next((r[f"{camera}_file"] for r in rows if r[f"{camera}_file"]), None)
    if name is None:
        return None
    if name.endswith(".npy"):
        return np.load(Path(folder) / name, mmap_mode="r").shape[:2]
    with (Path(folder) / name).open("rb") as f:                    # PNG: IHDR width, height at bytes 16 to 24
        head = f.read(24)
    return int.from_bytes(head[20:24], "big"), int.from_bytes(head[16:20], "big")


def frame_angles(rows, log, s, camera):
    """For each recorded pair, when `camera`'s frame was exposed: (plate rotation deg, plate speed deg/s);
    NaN where the camera has no frame or the log no angle."""
    times = np.array([r[f"{camera}_time"] if r[f"{camera}_file"] else np.nan for r in rows], float) - s["delay"][camera]
    angle = recording.angle_at(times, log[0], log[1])
    speed = np.abs(recording.angle_at(times + 0.05, log[0], log[1]) - recording.angle_at(times - 0.05, log[0], log[1])) / 0.1
    return s["sign"] * (angle - s["zero"]), speed


def wedge_middle(wedge):
    w0, w1 = wedge
    return (w0 + ((w1 - w0) % 360) / 2) % 360


def plan(rows, log, area, s, shapes):
    """Which picture of each camera shows `area` best in each layer (see the module's docstring). `shapes` =
    {camera: picture (height, width)}. Returns [{"pass", "thermal": i, "optical": j, "ranked": {camera: [all
    candidates, best first]}}] in time order, i, j = indexes into `rows` (None: that camera never saw the area
    in that pass), and per camera the arrays behind it: {camera: {"rotation", "speed", "in_wedge", "whole"}}."""
    corners = np.array(area["corners"], float)
    m = cv2.moments(np.float32(corners))
    centre = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else tuple(corners.mean(0))
    phi = math.degrees(math.atan2(centre[1], centre[0]))
    middles = np.radians([wedge_middle(s["wedges"][c]) for c in CAMERAS])
    common = math.degrees(math.atan2(np.sin(middles).sum(), np.cos(middles).sum()))   # between the two wedges
    best, info = {}, {}
    for camera in CAMERAS:
        rotation, speed = frame_angles(rows, log, s, camera)
        info[camera] = {"rotation": rotation, "speed": speed, "in_wedge": np.zeros(len(rows), bool),
                        "whole": np.zeros(len(rows), bool)}
        if shapes.get(camera) is None:
            continue
        ok = np.flatnonzero(np.isfinite(rotation))
        view = getattr(dual_camera, f"{camera.upper()}_VIEW")
        there = turn(corners[None], rotation[ok][:, None])                       # (pictures, corners, 2)
        inside = Outline(picture_outline(view, tuple(shapes[camera]))).contains_points(
            there.reshape(-1, 2)).reshape(len(ok), -1)
        psi = phi + rotation[ok]                                                 # the centre's direction, deg
        w0, w1 = s["wedges"][camera]
        in_wedge = (psi - w0) % 360 <= (w1 - w0) % 360
        off = np.abs((psi - wedge_middle(s["wedges"][camera]) + 180) % 360 - 180)
        info[camera]["in_wedge"][ok], info[camera]["whole"][ok] = in_wedge, inside.all(1)
        passes = np.round((psi - common) / 360).astype(int)
        for k in np.flatnonzero(inside.any(1)):
            key = (bool(inside[k].all()), bool(speed[ok[k]] < SHARP), bool(in_wedge[k]), -off[k], inside[k].mean())
            best.setdefault(camera, {}).setdefault(passes[k], []).append((key, int(ok[k])))
    ranked = {c: {p: [k for _, k in sorted(v, key=lambda x: x[0], reverse=True)] for p, v in best.get(c, {}).items()}
              for c in CAMERAS}
    layers = [{"pass": p, **{c: ranked[c].get(p, [None])[0] for c in CAMERAS},
               "ranked": {c: ranked[c].get(p, []) for c in CAMERAS}} for p in set(ranked["thermal"]) | set(ranked["optical"])]
    return sorted(layers, key=lambda L: min(rows[i]["timestamp"] for i in (L["thermal"], L["optical"]) if i is not None)), info


def broken(folder, rows, k):
    """Whether the thermal frame of rows[k] is broken: its median more than GLITCH deg C from the median of its
    two neighbours on each side (a broken frame may come twice)."""
    def median(i):
        return float(np.nanmedian(load_picture(folder, rows[i], "thermal"))) if rows[i]["thermal_file"] else math.nan
    around = [median(i) for i in (k - 2, k - 1, k + 1, k + 2) if 0 <= i < len(rows)]
    around = [m for m in around if not math.isnan(m)]
    return bool(around) and abs(median(k) - float(np.median(around))) > GLITCH


def wrap(deg):
    """deg in -180 to 180 (the rotations from the log keep counting turns)."""
    return float((deg + 180) % 360 - 180)


def load_picture(folder, row, camera):
    """The recorded picture of `camera` in `row`: deg C (float32) or BGR."""
    path = Path(folder) / row[f"{camera}_file"]
    return np.load(path) if camera == "thermal" else cv2.imread(str(path))


def layer_pair(folder, rows, layer, info):
    """The pair of one layer: thermal from its thermal frame, optical from its optical frame (maybe different
    pairs), each with its own rotation."""
    i, j = layer["thermal"], layer["optical"]
    temps = load_picture(folder, rows[i], "thermal") if i is not None else np.full((480, 640), np.nan, np.float32)
    optical = load_picture(folder, rows[j], "optical") if j is not None else placeholder("Optical: MOKOSE UC50")
    t_rot = wrap(info["thermal"]["rotation"][i]) if i is not None else None
    o_rot = wrap(info["optical"]["rotation"][j]) if j is not None else None
    first = rows[i if i is not None else j]
    return FramePair(first["timestamp"], np.zeros((*temps.shape, 3), np.uint8), temps, optical, i is not None,
                     j is not None, t_rot if t_rot is not None else o_rot, rows[i]["thermal_time"] if i is not None
                     else math.nan, rows[j]["optical_time"] if j is not None else math.nan, t_rot, o_rot)


def clear(area):
    """Take everything out of the area's history (its files, history.csv, layers.csv, the timelapse)."""
    for pattern in ("*_thermal.npy", "*_optical.png", "history.csv", "layers.csv", "timelapse.mp4"):
        for path in area["folder"].glob(pattern):
            path.unlink()


def extract(folder, rows, log, area, s, shapes, progress=print):
    """`area`'s pictures, one per layer and camera (plan), into its history (what it had is replaced) and
    layers.csv; then its timelapse. Returns the number of layers."""
    folder = Path(folder)
    layers, info = plan(rows, log, area, s, shapes)
    clear(area)
    z_at = (lambda t: float(np.interp(t, log[0], log[2]))) if log[2] is not None else (lambda t: math.nan)
    skipped = 0
    with (area["folder"] / "layers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, LAYER_COLUMNS)
        writer.writeheader()
        for n, layer in enumerate(layers, 1):
            good = next((k for k in layer["ranked"]["thermal"][:5] if not broken(folder, rows, k)), None)
            skipped += layer["thermal"] is not None and good != layer["thermal"]
            layer["thermal"] = good
            if layer["thermal"] is None and layer["optical"] is None:
                continue
            pair = layer_pair(folder, rows, layer, info)
            frames = {c: rows[layer[c]]["frame"] if layer[c] is not None else "" for c in CAMERAS}
            done = record(pair, [area], f"recordings/{folder.name}: thermal {frames['thermal'] or '-'}, "
                                        f"optical {frames['optical'] or '-'}")
            row = dict.fromkeys(LAYER_COLUMNS, "")
            row.update(layer=n, stem=done[area["name"]]["stem"] if done else "")
            when = [rows[layer[c]][f"{c}_time"] - s["delay"][c] for c in CAMERAS if layer[c] is not None]
            row["z_mm"] = f"{z_at(min(when)):.3f}"
            for c in CAMERAS:
                k = layer[c]
                if k is not None:
                    row.update({f"{c}_frame": rows[k]["frame"], f"{c}_time": f"{rows[k][f'{c}_time']:.3f}",
                                f"{c}_rotation_deg": f"{wrap(info[c]['rotation'][k]):.3f}",
                                f"{c}_speed_deg_s": f"{info[c]['speed'][k]:.2f}", f"{c}_in_wedge": int(info[c]["in_wedge"][k])})
            writer.writerow(row)
            if n % 10 == 0 or n == len(layers):
                progress(f"{area['name']}: layer {n} of {len(layers)}")
    if skipped:
        progress(f"{area['name']}: {skipped} broken thermal frame{'s' * (skipped != 1)} left out (another of the layer taken)")
    timelapse(area, s["fps"])
    return len(layers)


def load_layers(area):
    """layers.csv of the area as dicts (text), {} per stem."""
    path = area["folder"] / "layers.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["stem"]: r for r in csv.DictReader(f)}


def timelapse(area, fps=FPS):
    """The area's history as timelapse.mp4 in its folder: one frame per layer (picture), thermal in one colour
    scale for all of them (1 to 99.5 percentile) | optical, with the layer, z and time. Returns the path or None."""
    rows = load_history(area)
    if not rows:
        return None
    layers = load_layers(area)
    temps = [entry(area, r)[0] for r in rows]
    values = np.concatenate([t[np.isfinite(t)] for t in temps if t is not None] or [np.zeros(0)])
    low, high = np.percentile(values, (1, 99.5)) if values.size else (0, 1)
    xs, ys, inside = area_grid(area, "optical")
    scale = PANEL / max(len(xs), len(ys))
    w, h = 2 * (round(len(xs) * scale) // 2), 2 * (round(len(ys) * scale) // 2)   # even: what codecs want
    bar = 58
    path = area["folder"] / "timelapse.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * w + 10, h + bar))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for n, (row, t) in enumerate(zip(rows, temps), 1):
        frame = np.full((h + bar, 2 * w + 10, 3), 245, np.uint8)
        _, colours = entry(area, row)
        if t is not None:
            grey = np.uint8(np.clip((np.nan_to_num(t, nan=low) - low) / max(high - low, 1e-6) * 255, 0, 255))
            shown = cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO)
            shown[~np.isfinite(t)] = 235
            frame[bar:, :w] = cv2.resize(shown, (w, h), interpolation=cv2.INTER_NEAREST)
        if colours is not None:
            seen = colours[..., 3:] > 0
            frame[bar:, w + 10:] = cv2.resize(np.where(seen, colours[..., :3], 235).astype(np.uint8), (w, h),
                                              interpolation=cv2.INTER_AREA)
        layer = layers.get(row["stem"], {})
        z = f"   z {float(layer['z_mm']):.2f} mm" if layer.get("z_mm") not in (None, "", "nan") else ""
        cv2.putText(frame, f"{area['name']}   layer {layer.get('layer', n)} of {len(rows)}{z}   {row['time'][:19]}",
                    (8, 22), font, 0.55, (31, 41, 51), 1, cv2.LINE_AA)
        for x, camera, text in ((8, "thermal", f"thermal {low:.1f} to {high:.1f} C"), (w + 18, "optical", "optical")):
            speed = layer.get(f"{camera}_speed_deg_s")
            if speed:
                text += f"   frame {layer[f'{camera}_frame']}, " + ("standing" if float(speed) < SHARP else f"{float(speed):.0f} deg/s")
                text += "" if layer.get(f"{camera}_in_wedge") == "1" else ", outside the wedge"
            cv2.putText(frame, text, (x, 46), font, 0.45, (107, 114, 128), 1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    print(f"{area['name']}: timelapse of {len(rows)} layers at {fps:g} frames/s -> {path}")
    return path


def job_areas(job, root):
    """The job's melted islands (defect_detection.monitored_areas) as areas in `root`, named
    "<job> NNN"; existing names are left. Returns how many were made."""
    from defect_detection import monitored_areas
    have = {a["name"] for a in load_areas(root)}
    made = 0
    for a in monitored_areas(job):
        if a["name"] not in have:
            new_area(a["name"], a["corners"], root, job=job["name"], island=a["island"], area_mm2=a["area_mm2"])
            made += 1
    return made


def main():
    parser = argparse.ArgumentParser(description="Per area one picture per layer from a picture recording, and timelapses.")
    parser.add_argument("folder", help="recordings/<start>")
    parser.add_argument("--job-areas", action="store_true", help="make areas from the job's melted islands")
    parser.add_argument("--area", action="append", default=[], help="extract this area (more than once: several)")
    parser.add_argument("--all", action="store_true", help="extract every area of the recording")
    args = parser.parse_args()
    folder = Path(args.folder)
    s = load_settings(folder)
    rows = recording.load_index(folder)
    print(f"{folder}: {len(rows)} pairs; angle log {s['angles']}; job {s['job']}")
    print(f"sign {s['sign']:g}, zero {s['zero']:g} deg, delays thermal {s['delay']['thermal']:g} s / optical "
          f"{s['delay']['optical']:g} s, wedges {s['wedges']}")
    root = folder / "areas"
    if args.job_areas:
        from defect_detection import load_job
        print(f"{job_areas(load_job(s['job']), root)} areas made from the job")
    areas = load_areas(root)
    print("Areas:", ", ".join(a["name"] for a in areas) or "none (--job-areas makes them from the job)")
    chosen = areas if args.all else [a for a in areas if a["name"] in args.area]
    if chosen:
        log = load_log(s["angles"])
        shapes = {c: picture_shape(folder, rows, c) for c in CAMERAS}
        for area in chosen:
            print(f"{area['name']}: {extract(folder, rows, log, area, s, shapes)} layers")


if __name__ == "__main__":
    main()
