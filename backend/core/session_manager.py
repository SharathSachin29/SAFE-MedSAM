"""Session-isolated upload and inference result storage with safe filenames & TTL cleanup."""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from backend.core.config import Settings
from backend.core.exceptions import NotFoundError, ValidationError

_SAFE_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")


def _validate_id(value: str, label: str) -> str:
    if not _SAFE_ID_RE.match(value or ""):
        raise ValidationError(f"Invalid {label} format.", code=f"invalid_{label}")
    return value


class SessionManager:
    """Stores uploaded NIfTI volumes and inference results safely inside runtime/."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_runtime_dirs()
        self._lock = threading.Lock()
        self._images: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def _ensure_session(self, session_id: Optional[str]) -> str:
        sid = session_id if (session_id and _SAFE_ID_RE.match(session_id)) else uuid.uuid4().hex[:16]
        if sid not in self._sessions:
            self._sessions[sid] = {"created_at": time.time(), "images": set(), "results": set()}
        return sid

    def register_image(
        self,
        *,
        image_id: str,
        file_path: Path,
        metadata: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.cleanup_expired()
        with self._lock:
            sid = self._ensure_session(session_id)
            record = {
                "image_id": image_id,
                "session_id": sid,
                "file_path": str(file_path.resolve()),
                "created_at": time.time(),
                "metadata": metadata,
            }
            self._images[image_id] = record
            self._sessions[sid]["images"].add(image_id)
            return record

    def get_image(self, image_id: str) -> Dict[str, Any]:
        _validate_id(image_id, "image_id")
        with self._lock:
            rec = self._images.get(image_id)
            if rec is None:
                raise NotFoundError(f"Image '{image_id}' not found or expired.", code="image_not_found")
            path = Path(rec["file_path"])
            if not path.is_file():
                raise NotFoundError(f"Stored file for image '{image_id}' is missing.", code="image_file_missing")
            return rec

    def save_result(
        self,
        *,
        result_id: str,
        image_id: str,
        payload: Dict[str, Any],
        mask_path: Path,
        overlay_path: Optional[Path] = None,
        nifti_export_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            img_rec = self._images.get(image_id)
            sid = img_rec["session_id"] if img_rec else self._ensure_session(None)
            rec = {
                "result_id": result_id,
                "image_id": image_id,
                "session_id": sid,
                "created_at": time.time(),
                "payload": payload,
                "mask_path": str(mask_path.resolve()),
                "overlay_path": str(overlay_path.resolve()) if overlay_path else None,
                "nifti_export_path": str(nifti_export_path.resolve()) if nifti_export_path else None,
            }
            self._results[result_id] = rec
            self._sessions[sid]["results"].add(result_id)
            meta_p = self.settings.results_dir / f"{result_id}.json"
            meta_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return rec

    def get_result(self, result_id: str) -> Dict[str, Any]:
        _validate_id(result_id, "result_id")
        with self._lock:
            rec = self._results.get(result_id)
            if rec is None:
                raise NotFoundError(f"Result '{result_id}' not found or expired.", code="result_not_found")
            return rec

    def delete_session(self, session_id: str) -> Dict[str, Any]:
        _validate_id(session_id, "session_id")
        removed_images = 0
        removed_results = 0
        with self._lock:
            sess = self._sessions.pop(session_id, None)
            if sess is None:
                raise NotFoundError(f"Session '{session_id}' not found.", code="session_not_found")
            for iid in list(sess["images"]):
                rec = self._images.pop(iid, None)
                if rec:
                    Path(rec["file_path"]).unlink(missing_ok=True)
                    removed_images += 1
            for rid in list(sess["results"]):
                rec = self._results.pop(rid, None)
                if rec:
                    for key in ("mask_path", "overlay_path", "nifti_export_path"):
                        if rec.get(key):
                            Path(rec[key]).unlink(missing_ok=True)
                    (self.settings.results_dir / f"{rid}.json").unlink(missing_ok=True)
                    removed_results += 1
        return {"session_id": session_id, "removed_images": removed_images, "removed_results": removed_results}

    def cleanup_expired(self) -> int:
        cutoff = time.time() - self.settings.session_ttl_sec
        expired = []
        with self._lock:
            for sid, sess in self._sessions.items():
                if sess["created_at"] < cutoff:
                    expired.append(sid)
        for sid in expired:
            try:
                self.delete_session(sid)
            except NotFoundError:
                pass
        return len(expired)

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "images": len(self._images),
                "results": len(self._results),
            }
