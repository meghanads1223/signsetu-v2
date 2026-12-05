"""Endpoints for the Translator (signs -> English) and the Reverse module (English -> signs)."""
import json
import re
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

from . import grammar

ROOT = Path(__file__).resolve().parents[2]
LABELS_FILE = ROOT / "data" / "dataset" / "labels.json"
SIGNS_DIR = ROOT / "frontend" / "public" / "signs"

router = APIRouter(tags=["language"])


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def vocab_entries():
    with open(LABELS_FILE, encoding="utf-8") as f:
        labels = json.load(f)
    entries = []
    for label in labels:
        slug = slugify(label)
        has_video = (SIGNS_DIR / f"{slug}.mp4").exists()
        entries.append({"label": label, "slug": slug, "video": f"/signs/{slug}.mp4" if has_video else None})
    return entries


class TranslateRequest(BaseModel):
    signs: list[str] = Field(max_length=60)


class ReverseRequest(BaseModel):
    text: str = Field(max_length=500)


@router.get("/vocab")
def vocab():
    return {"signs": vocab_entries()}


@router.post("/translate")
def translate_signs(req: TranslateRequest):
    return grammar.translate(req.signs)


@router.post("/reverse")
def reverse_text(req: ReverseRequest):
    result = grammar.reverse(req.text)
    lookup = {grammar.key_of(v["label"]): v for v in vocab_entries()}

    signs = []
    for s in result["signs"]:
        v = lookup.get(s["key"]) if s["key"] else None
        signs.append({
            "word": s["word"],
            "label": s["label"],
            "available": v is not None,
            "video": v["video"] if v else None,
        })

    notes = list(result["notes"])
    if any(s["label"] and not s["available"] for s in signs):
        notes.append("Some words follow the grammar rules but have no sign video yet (shown in grey).")
    if any(s["available"] and not s["video"] for s in signs):
        notes.append("Sign videos are missing. Run: python backend\\scripts\\prepare_sign_videos.py")
    return {"signs": signs, "notes": notes}
