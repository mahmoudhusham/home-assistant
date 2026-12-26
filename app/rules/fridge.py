"""Deterministic recipe rules: recipes may only use confirmed ingredients + pantry staples."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import settings
from ..knowledge import recipes
from ..schemas import RecipeSuggestion

# confirmed ingredient -> generic ingredients it also satisfies
COVERS = {"chicken_breast": {"chicken"}, "ground_beef": {"beef"}}


@dataclass
class FridgePlan:
    have: list[str]
    candidates: list[RecipeSuggestion]
    suggestions: list[RecipeSuggestion]
    rules_applied: list[str]


def pantry() -> set[str]:
    return set(settings()["fridge"]["pantry_staples"])


def expand(have: set[str]) -> set[str]:
    out = set(have)
    for h in have:
        out |= COVERS.get(h, set())
    return out


def score(recipe: dict, have: set[str]) -> RecipeSuggestion:
    ing = recipe["ingredients"]
    avail = expand(have)
    uses = [i for i in ing if i in avail]
    missing = [i for i in ing if i not in avail and i not in pantry()]
    return RecipeSuggestion(id=recipe["id"], name=recipe["name"], uses=uses, missing=missing,
                            time_min=recipe["time_min"], steps=recipe["steps"])


def plan(ingredients: list[str], diet: str | None = None) -> FridgePlan:
    have = {i.strip().lower() for i in ingredients if i}
    cfg = settings()["fridge"]
    pool = [r for r in recipes() if not diet or diet in r["diet"]]
    scored = [score(r, have) for r in pool]
    scored = [s for s in scored if s.uses]
    scored.sort(key=lambda s: (len(s.missing), -len(s.uses), s.time_min))
    cands = scored[: cfg["candidates_for_llm"]]
    rules = ["Recipes use only confirmed ingredients plus pantry staples",
             "Everything else is listed as missing",
             "Ranked by fewest missing items, then most ingredients used"] + (
        [f"Diet filter: {diet}"] if diet else [])
    return FridgePlan(sorted(have), cands, cands[: cfg["suggestions"]], rules)
