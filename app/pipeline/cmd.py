import subprocess

def _run_command(
    command: list[str],
    *,
    cwd: str | None = None,
    timeout: int,
    error_message: str,
    raise_on_error: bool = True,
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{error_message}：超时（{timeout} 秒）") from exc
    if raise_on_error and result.returncode != 0:
        detail = (result.stderr or "").strip() or (result.stdout or "")[-1200:]
        raise RuntimeError(detail or error_message)
    return result

