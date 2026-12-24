"""Permanently kept labels: how many per class, which still need more, and corrections."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import config as cfg
from src.features.known_defects_registry import get_known_defect_names
from src.pipeline import label_store

router = APIRouter(prefix="/api/v2/labels", tags=["labels"])


class RenameRequest(BaseModel):
    new_name: str = Field(min_length=1, max_length=100)


def _changed(count: int, name: str) -> dict:
    if not count:
        raise HTTPException(404, f"No kept labels from earlier runs are named '{name}'. "
                                 "Clusters of the current run are renamed on the Clusters page.")
    return {"changed": count}


@router.get("")
def get_labels():
    return {
        "classes": label_store.class_counts(),
        "earlier": label_store.earlier_counts(),
        "waiting": label_store.waiting_classes(),
        "needed_per_new_class": cfg.LLM_MIN_CROPS_PER_CLASS,
        "new_since_last_fine_tune": label_store.new_labels(),
        "known_classes": get_known_defect_names(),
    }


@router.post("/{class_name}/rename")
def rename(class_name: str, req: RenameRequest):
    return _changed(label_store.rename_class(class_name, req.new_name), class_name)


@router.delete("/{class_name}")
def forget(class_name: str):
    """Remove a class's labels of earlier runs from future fine-tunes."""
    return _changed(label_store.rename_class(class_name, None), class_name)
