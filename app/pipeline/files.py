import hashlib
import os
import shutil

def _copy_if_exists(src: str, dst: str) -> bool:
    if not src or not os.path.exists(src):
        return False
    if os.path.abspath(src) == os.path.abspath(dst):
        return True
    shutil.copy2(src, dst)
    return True


def _source_asset_key(normalized_source_url: str) -> str:
    digest = hashlib.sha256((normalized_source_url or "").encode("utf-8")).hexdigest()
    return digest[:16]


def _source_asset_dir(asset_root: str, normalized_source_url: str) -> str:
    return os.path.join(asset_root, _source_asset_key(normalized_source_url))


def _remove_file(path: str) -> None:
    if not path or not os.path.isfile(path):
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _cleanup_intermediate_media(work_dir: str, *, preserve_paths: set[str] | None = None) -> int:
    if not work_dir or not os.path.isdir(work_dir):
        return 0
    preserve = {os.path.abspath(p) for p in (preserve_paths or set()) if p}
    try:
        names = os.listdir(work_dir)
    except OSError:
        return 0
    removed = 0
    for name in names:
        if not (
            name.startswith("frame-source.")
            or name.startswith("audio.")
            or name.startswith("audio-transcribe")
        ):
            continue
        path = os.path.join(work_dir, name)
        if os.path.abspath(path) in preserve:
            continue
        if os.path.isfile(path):
            _remove_file(path)
            removed += 1
    return removed

