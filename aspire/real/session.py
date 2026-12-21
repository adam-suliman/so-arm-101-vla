"""Isolated, read-only Codex calls for review and search skill evolution."""

import hashlib
import json

import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone

if __package__:
    from . import codex_profiles as profiles
else:
    import codex_profiles as profiles

HERE = Path(__file__).resolve().parent
STORE = HERE.parent / "runs/real/codex"
# This ID groups local evidence. Never resume a cloud thread with it.
SID = STORE / "instance.txt"


def instance_id():
    STORE.mkdir(parents=True, exist_ok=True)
    if not SID.exists():
        try:
            with SID.open("x", encoding="ascii") as stream:
                stream.write(str(uuid.uuid4()) + "\n")
        except FileExistsError:
            pass
    return str(uuid.UUID(SID.read_text(encoding="ascii").strip()))


PROFILES = profiles.PRESETS
# Only the launcher sets this in its subprocess. No user-wide Codex changes.
PROFILE_KEY = os.environ.get("ASPIRE_CODEX_PROFILE", "astra")
if PROFILE_KEY not in PROFILES:
    raise ValueError("Неизвестный профиль Codex в ASPIRE")
SETTINGS = json.loads(os.environ.get(profiles.SETTINGS_ENV, "{}"))
OBSERVER_PROFILE = SETTINGS["decision"] if SETTINGS else PROFILES[PROFILE_KEY].copy()
MODEL = OBSERVER_PROFILE["model"]
PROFILE_ID = profiles.identifier(OBSERVER_PROFILE)
PROFILE_LABEL = profiles.label(OBSERVER_PROFILE)


def profile_for(stage, observer=True, effort=None):
    if stage not in profiles.STAGES:
        raise ValueError("Неизвестный этап Codex")
    if SETTINGS:
        return SETTINGS[stage].copy()
    if observer:
        return OBSERVER_PROFILE.copy()
    return dict(
        model=MODEL,
        effort=effort or ("low" if stage == "decision" else "medium"),
        service_tier="default",
    )


def reasoning_args(effort, observer=False):
    return profiles.cli_options(profile_for("decision", observer, effort))


def turn(
    prompt, images=(), effort="medium", schema=None, *, isolated, observer=False, stage="review"
):
    profile = profile_for(stage, observer, effort)
    import msvcrt

    store = Path(isolated).resolve()
    store.mkdir(parents=True, exist_ok=True)
    with (store / "session.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        thread = None
        dest = store / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        dest.mkdir()
        (dest / "prompt.md").write_text(prompt, encoding="utf-8")
        cli = shutil.which("codex.exe")
        if not cli:
            raise RuntimeError("Не найден Codex CLI")
        args = [
            cli,
            "exec",
            "-s",
            "read-only",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--disable",
            "shell_tool",
            "-m",
            profile["model"],
            *profiles.cli_options(profile),
            "--json",
        ]
        args += ["--ephemeral"]
        if schema:
            args += ["--output-schema", str(Path(schema).resolve())]
        imgs = []
        for i, path in enumerate(images):
            src = Path(path).resolve()
            copy = dest / (f"{i + 1}" + src.suffix)
            shutil.copyfile(src, copy)
            imgs.append(
                dict(
                    path=os.path.relpath(src, HERE),
                    sha256=hashlib.sha256(copy.read_bytes()).hexdigest(),
                )
            )
            args += ["--image", str(copy)]
        args += ["-o", str(dest / "answer.md"), "-"]
        meta = dict(
            **profile,
            profile=profiles.identifier(profile),
            stage=stage,
            thread=thread,
            images=imgs,
            cli=subprocess.check_output([cli, "--version"], text=True).strip(),
        )

        def checkpoint():
            (dest / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        checkpoint()
        start = time.perf_counter()
        print(dest, flush=True)
        seen = False
        with (dest / "stderr.txt").open("wb") as err, (dest / "events.jsonl").open("xb") as log:
            with subprocess.Popen(
                args,
                cwd=dest,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW,
            ) as proc:
                proc.stdin.write(prompt.encode("utf-8"))
                proc.stdin.close()
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    event = json.loads(line)
                    kind = event.get("type")
                    if kind == "thread.started":
                        candidate = str(uuid.UUID(event["thread_id"]))
                        if thread and candidate != thread:
                            proc.terminate()
                            raise RuntimeError("CLI сменил контекст")
                        if not thread:
                            with (dest / "thread.txt").open("x", encoding="ascii") as idfile:
                                idfile.write(candidate + "\n")
                                idfile.flush()
                                os.fsync(idfile.fileno())
                            thread = candidate
                        seen = True
                        meta["thread"] = thread
                        checkpoint()
                        print("Thread", thread, flush=True)
                    if kind == "turn.completed":
                        meta["usage"] = event.get("usage")
                    if kind in ("error", "turn.failed"):
                        print(str(event)[:500], flush=True)
                meta.update(seconds=round(time.perf_counter() - start, 3), exit=proc.wait())
                checkpoint()
        if not seen or meta["exit"] or "usage" not in meta or not (dest / "answer.md").exists():
            print((dest / "stderr.txt").read_text(encoding="utf-8", errors="replace")[-900:])
            raise RuntimeError("Ответ не подтверждён, все данные сохранены в " + str(dest))
        return dest
