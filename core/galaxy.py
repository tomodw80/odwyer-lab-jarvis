"""The notes galaxy: every note Jarvis can see is a star, and the ones he uses glow.

The core works out where the stars go; the app only draws what it's told.

Layout
  Each note's position comes from its average embedding (the mean of its chunks' vectors),
  flattened to 2D with PCA in plain numpy, so notes on similar subjects sit close together.
  Positions are saved in the note's own index row (x, y) and never recalculated on their own:
  a new note is placed near its closest neighbours, in a free spot, and no other star moves.
  Only rearrange() (Tom's "Rearrange" in the panel's right-click menu) lays everything out again.
  Work notes are placed after the others, so a work note never shifts a personal star.

What the app is told (core/server.py lists the messages)
  galaxy  the star list for the current conversation tag: id, title, tag, folder, position, size,
          a red ring if the injection guard withheld any of its chunks, and its constellation link
  recall  the note ids and scores picked for the question being answered
  Neither ever carries note text. Work stars are only included when the conversation is tagged
  work (law 8, and the same rule recall follows).

Opening a note
  The app sends an id, never a path. open_note looks the id up in the index, checks the path
  resolves inside data_dir and ends in .md, and opens it in Tom's .md app (Notepad if there isn't
  one). It's a gate tool, galaxy.open_note, so it's refused while stood down and every open is in
  the audit log by note id only.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from core.gate import Gate, ToolFailed, ToolResult

OPEN_NOTE = "galaxy.open_note"
LINK_MIN_SIMILARITY = 0.80  # Tom's starter notes sit 0.76-0.84 apart; a stray one-line capture far lower
MIN_GAP = 0.2  # smallest distance between a new star and any other, in layout units ([-1, 1])
PLACE_NEIGHBOURS = 3


# ---------------------------------------------------------------- layout


def pca_2d(vectors: np.ndarray) -> np.ndarray:
    """Flatten n vectors to n points in 2D, scaled into [-1, 1]. Deterministic: each axis is
    turned so its largest loading is positive, so the same notes always give the same picture."""
    n = len(vectors)
    if n == 0:
        return np.zeros((0, 2))
    if n == 1:
        return np.zeros((1, 2))
    centred = vectors - vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axes = vt[:2]
    for i in range(len(axes)):
        if axes[i][np.argmax(np.abs(axes[i]))] < 0:
            axes[i] = -axes[i]
    pts = centred @ axes.T
    if pts.shape[1] == 1:
        pts = np.hstack([pts, np.zeros((n, 1))])
    scale = np.abs(pts).max()
    return pts / scale * 0.85 if scale > 1e-9 else np.zeros((n, 2))


def _angle(note_id: int) -> float:
    """A fixed starting direction per note, so placing it is repeatable."""
    return int(hashlib.sha256(str(note_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF * 2 * math.pi


def place(new: dict, placed: list[dict]) -> tuple[float, float]:
    """A spot for one new star near its closest placed neighbours, clear of every other star."""
    if placed:
        sims = np.array([float(p["vec"] @ new["vec"]) for p in placed])
        top = np.argsort(-sims)[:PLACE_NEIGHBOURS]
        weights = np.clip(sims[top], 0, None) ** 4 + 1e-9
        base = np.array([[placed[i]["x"], placed[i]["y"]] for i in top])
        centre = (weights[:, None] * base).sum(axis=0) / weights.sum()
    else:
        centre = np.zeros(2)
    others = np.array([[p["x"], p["y"]] for p in placed]) if placed else np.zeros((0, 2))
    start = _angle(new["id"])
    for ring in range(0, 40):
        radius = 0.0 if ring == 0 else MIN_GAP * (0.6 + 0.35 * ring)
        for step in range(1 if ring == 0 else 12):
            a = start + step * (2 * math.pi / 12)
            spot = np.clip(centre + radius * np.array([math.cos(a), math.sin(a)]), -1.0, 1.0)
            if not len(others) or np.min(np.linalg.norm(others - spot, axis=1)) >= MIN_GAP:
                return float(spot[0]), float(spot[1])
    return float(centre[0]), float(centre[1])  # a very crowded sky: sit on the centre


def place_new(vault, first_layout: bool = True) -> int:
    """Give a position to every note that hasn't got one, without moving any other star.
    If no star has a place yet, that's the first layout: a full PCA layout, which moves nothing
    because there was nothing to move. Returns how many were placed."""
    rows = vault.galaxy_rows(include_work=True)
    placed = [r for r in rows if r["x"] is not None and r["y"] is not None]
    if first_layout and not placed and any(r["tag"] != "work" for r in rows):
        return rearrange(vault)
    todo = [r for r in rows if r["x"] is None or r["y"] is None]
    todo.sort(key=lambda r: (r["tag"] == "work", r["id"]))  # work last: never a neighbour of a personal one
    new = {}
    for r in todo:
        pool = [p for p in placed if r["tag"] == "work" or p["tag"] != "work"]
        r["x"], r["y"] = place(r, pool)
        new[r["id"]] = (r["x"], r["y"])
        placed.append(r)
    if new:
        vault.set_positions(new)
    return len(new)


def rearrange(vault) -> int:
    """Tom asked for it: lay every star out again from scratch. Returns the number of stars."""
    rows = vault.galaxy_rows(include_work=True)
    others = [r for r in rows if r["tag"] != "work"]
    pts = pca_2d(np.stack([r["vec"] for r in others])) if others else np.zeros((0, 2))
    positions = {r["id"]: (float(x), float(y)) for r, (x, y) in zip(others, pts)}
    positions.update({r["id"]: None for r in rows if r["tag"] == "work"})  # re-placed next
    vault.set_positions(positions)
    place_new(vault, first_layout=False)
    return len(rows)


# ---------------------------------------------------------------- messages for the app


def _folder(rel: str) -> str:
    return str(Path(rel).parent.as_posix())


def galaxy_message(vault, view: str, *, persist: bool = True) -> dict:
    """The star list for a conversation tagged `view`. Work stars only when view is work.

    persist=False lays out unplaced notes for this message without saving (preflight uses it)."""
    if persist:
        place_new(vault)
    rows = vault.galaxy_rows(include_work=(view == "work"))
    if not persist and any(r["x"] is None for r in rows):
        placed = [r for r in rows if r["x"] is not None]
        for r in rows:
            if r["x"] is None:
                r["x"], r["y"] = place(r, placed)
                placed.append(r)
    stars = []
    for r in rows:
        link = None
        best = LINK_MIN_SIMILARITY
        for o in rows:
            if o["id"] != r["id"]:
                sim = float(o["vec"] @ r["vec"])
                if sim >= best:
                    best, link = sim, o["id"]
        stars.append({"id": r["id"], "title": r["title"], "tag": r["tag"], "folder": _folder(r["rel"]),
                      "x": round(float(r["x"]), 4), "y": round(float(r["y"]), 4), "size": r["chunks"],
                      "ring": r["withheld"] > 0, "link": link})
    return {"type": "galaxy", "view": view, "stars": stars}


def recall_message(found, ask_id=None) -> dict:
    """The notes recall picked for this question, best first: ids and scores only."""
    best: dict[int, float] = {}
    for h in found.hits:
        best[h.note_id] = max(best.get(h.note_id, -1.0), float(h.score))
    stars = [{"id": nid, "score": round(score, 4)} for nid, score in sorted(best.items(), key=lambda kv: -kv[1])]
    return {"type": "recall", "id": ask_id, "stars": stars}


# ---------------------------------------------------------------- opening a note


def default_opener(path: Path) -> str:
    """Open in Tom's default app for .md files, or Notepad if there isn't one. Returns which."""
    try:
        os.startfile(str(path))  # noqa: S606 - a checked .md path inside data_dir, never from the app
        return "default app"
    except OSError as exc:
        if getattr(exc, "winerror", None) not in (1155, 1156, 1157):  # no app is associated with .md
            raise
    subprocess.Popen(["notepad.exe", str(path)], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return "Notepad"


def checked_note_path(vault, note_id, view: str) -> Path:
    """The note's file, after every check. Raises ToolFailed with a reason safe to show Tom."""
    try:
        note_id = int(note_id)
    except (TypeError, ValueError):
        raise ToolFailed("that isn't a note id") from None
    n = vault.note(note_id)
    if n is None:
        raise ToolFailed(f"there's no note {note_id} in my index")
    if n["tag"] == "work" and view != "work":
        raise ToolFailed("that's a work note, and this conversation isn't tagged work")
    root = vault.data_dir.resolve()
    path = (vault.data_dir / n["rel"]).resolve()
    if not path.is_relative_to(root):
        raise ToolFailed(f"note {note_id}'s path is outside the data folder, so I won't open it")
    if path.suffix.lower() != ".md":
        raise ToolFailed(f"note {note_id} isn't a .md file, so I won't open it")
    if not path.is_file():
        raise ToolFailed(f"note {note_id}'s file isn't there any more")
    return path


def register(gate: Gate, vault, opener=default_opener) -> None:
    def open_note(note_id: int, view: str) -> ToolResult:
        path = checked_note_path(vault, note_id, view)
        how = opener(path)
        return ToolResult(receipt=f"note {int(note_id)} opened ({how})", summary=f"note {int(note_id)} opened")

    gate.register(OPEN_NOTE, open_note, summarise_input=lambda a, t: f"note {a.get('note_id')}")
