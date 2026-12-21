"""Отдельное управление CPU для дополнительного сравнения SO101, без изменения основных запусков."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from simv4_pi_fetch import ROOT, SO_REVISION, SO_SHA, SO_SIZE, digest

OUT = ROOT / "outputs/rabbit-sim-v4-pi"
DESC = ROOT / "experiments/rabbit-sim-v4-pi"
HERE = OUT / "so101"
RUN = HERE / "sim-key-t3"
PLAN = DESC / "so101-supplement-plan.json"
RESERVE = 2250
START = 4200
WORKER = 1250
TRAIN = [
    "all",
    "--model",
    "so101",
    "--dataset",
    "sim-key",
    "--times",
    "3",
    "--train-batch",
    "3",
    "--batch",
    "2",
    "--threads",
    "4",
    "--worker-mib",
    str(WORKER),
]
TEST = [
    "--model",
    "so101",
    "--input",
    "outputs/rabbit-sim-v4/sector24/input.npz",
    "--output",
    "outputs/rabbit-sim-v4-pi/so101/sim-key-t3/sector24.npz",
    "--all-heads",
    "--batch",
    "2",
    "--threads",
    "4",
    "--worker-mib",
    str(WORKER),
]


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp-{os.getpid()}")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(p)


def note(event, **fields):
    print(
        json.dumps(dict(event=event, utc=utc(), pid=os.getpid(), **fields), allow_nan=False),
        flush=True,
    )


def signal(command, folder=HERE):
    write(folder / "request.json", dict(command=command, utc=utc()))


def request(folder=HERE):
    path = folder / "request.json"
    return read(path)["command"] if path.is_file() else "run"


def primary():
    """Сверка реальных входных наблюдений, команд, физических исходов и контрольных таблиц."""
    files = {
        DESC / name
        for name in (
            "selection-pi05.json",
            "selection-pi0.json",
            "sector24-protocol.json",
            "sector24-results.json",
            "sector24-single-pi0.json",
            "sector24-comparison.json",
            "sector24-comparison.csv",
            "sector24-by-scene.csv",
            "results.json",
        )
    }
    files.update(
        [
            OUT / "fixed-val-input.npz",
            OUT / "fixed-val-teacher.npz",
            OUT / "initial_5.json",
            OUT / "initial_5.npz",
            OUT / "sim-key/manifest.json",
            OUT / "spatial/observations.npz",
            OUT / "spatial/observations-sector24.npz",
            ROOT / TEST[3],
        ]
    )
    reports = [read(DESC / "sector24-comparison.json")["trials"]]
    for tag in ("pi05", "pi0"):
        sealed = read(DESC / f"selection-{tag}.json")
        for path, sha in sealed["frozen_sha256"].items():
            if digest(ROOT / path) != sha:
                raise ValueError("Изменился исходный артефакт " + path)
            files.add(ROOT / path)
        reports.append(sealed["scores"])
    for report in reports:
        for item in report.values():
            folder = ROOT / item["engine"]
            for path, sha in (
                (ROOT / item["source"], item["source_sha256"]),
                (folder / "episodes.jsonl", item["rows_sha256"]),
            ):
                if digest(path) != sha:
                    raise ValueError("Изменился исходный прогон " + str(path))
                files.add(path)
            files.update([folder / "run.json", folder / "result.json", folder / "external.json"])
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def verify():
    plan = read(PLAN)
    if plan["primary_sha256"] != primary():
        raise ValueError("Изменились исходные серии, проверка SO101 приостановлена")
    for name, sha in plan["implementation_sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError("Изменилась реализация SO101 " + name)
    return len(plan["primary_sha256"])


def prepare():
    if not PLAN.exists():
        implementation = {
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in sorted((ROOT / "scripts").glob("simv4_pi*.py"))
        }
        info = dict(
            utc=utc(),
            id="so101-supplement",
            model="dongyoonkim/so101-pi05-base",
            revision=SO_REVISION,
            model_size=SO_SIZE,
            model_sha256=SO_SHA,
            restrictions="Reuses pi_val and sector24 only. Supplement after seeing primary results.",
            train="19 historical episodes, 57 observations, 8550 flow targets",
            validation=5,
            validation_rank=["max_success", "max_lift", "min_descend_fk_median_mm"],
            selectable=["base", "adapted", "readout"],
            comparison_only=["hybrid", "geometry", "pan_mean"],
            test=24,
            main="stable_overlap_after_release",
            secondary="full_containment",
            seed=1219047,
            train_args=TRAIN,
            allowed_train_batch_for_memory=[3, 2, 1],
            test_args=TEST,
            reserve_commit_mib=RESERVE,
            worker_budget_mib=WORKER,
            starting_commit_mib=START,
            primary_sha256=primary(),
            implementation_sha256=implementation,
        )
        write(PLAN, info)
    note("frozen", primary_files=verify(), plan_sha256=digest(PLAN))


def counts(folder=RUN):
    def blocks(sub, ext):
        return len(list((folder / sub).glob(ext)))

    return dict(
        train=blocks("train-features", "*.npz"),
        pilot=(folder / "pilot-inference.json").is_file(),
        validation_blocks=blocks("validation", "block-*.json"),
        sector_blocks=blocks("sector24-cache", "block-*.npz"),
        validation_complete=(folder / "validation.json").is_file(),
        test_complete=(folder / "sector24.json").is_file(),
    )


class Pause(Exception):
    pass


class Budget:
    """Проверка запаса как перед каждым батчем, так и внутри слоёв."""

    def __init__(self, stream, folder=HERE):
        self.stream, self.folder = stream, folder
        self.original = stream.guard
        self.phase = "startup"
        self.checks = 0
        self.lowest_commit = None

    def check(self, extra=0, *, boundary=False, startup=False):
        extra = math.ceil(extra)
        now = self.stream.memory()
        self.lowest_commit = min(self.lowest_commit or now["commit_mib"], now["commit_mib"])
        self.checks += 1
        threshold = max(RESERVE + extra, START if startup else 0)
        if now["commit_mib"] < threshold:
            raise Pause(f"commit {now['commit_mib']} < {threshold} MiB before {self.phase}")
        command = request(self.folder)
        if command == "immediate" or (boundary and command == "after-block"):
            raise Pause(command)
        try:
            self.original(extra)
        except MemoryError as error:
            raise Pause(str(error)) from error

    def before(self, name, extra=230):
        self.phase = name
        self.check(extra, boundary=True)
        info = dict(
            utc=utc(),
            pid=os.getpid(),
            phase=name,
            status="running",
            completed=counts(self.folder / "sim-key-t3"),
            **self.stream.memory(),
        )
        write(self.folder / "status.json", info)
        note("block", phase=name, completed=info["completed"], commit_mib=info["commit_mib"])

    def hook(self, obj, name):
        method = getattr(obj, name)

        @wraps(method)
        def before_block(*args, **kwargs):
            self.before(name)
            return method(*args, **kwargs)

        setattr(obj, name, before_block)

    def install(self):
        # Исходные модули по-прежнему проверяют свой собственный лимит.
        # Метод импорта с CUDA не вызывается, все веса остаются на CPU.
        self.stream.guard = self.check
        original_tensor = self.stream.Weights.tensor
        original_tokens = self.stream.Weights.tokens

        @wraps(original_tensor)
        def checked_tensor(instance, name):
            data = instance.index[name]
            a, b = data["data_offsets"]
            self.check((3 if data["dtype"] == "BF16" else 1) * (b - a) / 2**20 + 24)
            return original_tensor(instance, name)

        @wraps(original_tokens)
        def checked_tokens(instance, *args):
            self.check(32)
            return original_tokens(instance, *args)

        self.stream.Weights.tensor = checked_tensor
        self.stream.Weights.tokens = checked_tokens


@contextmanager
def exclusive():
    import msvcrt

    HERE.mkdir(exist_ok=True, parents=True)
    p = HERE / "worker.lock"
    with p.open("a+b") as f:
        if not p.stat().st_size:
            f.write(b"0")
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def run(opt):
    import simv4_pi_stream as stream

    stream.set_worker_budget(WORKER)
    stream.set_deadline(opt.stop_at_utc)
    guard = Budget(stream)
    with exclusive():
        if opt.resume:
            signal("run")
        state, reason = "failed", None
        try:
            guard.check(900, boundary=True, startup=True)
            n = verify()
            note(
                "slot",
                archive_files=n,
                launch=sys.argv,
                plan_sha256=digest(PLAN),
                **stream.memory(),
            )
            guard.install()
            guard.before("load_model", 750)
            import simv4_pi_flow as flow
            import simv4_pi_fit as fit
            import simv4_pi_predict as predict

            if fit.guard != stream.guard or predict.guard != stream.guard:
                raise RuntimeError("Не установлен контроль расхода")
            for group, names in [
                (flow, ["extract_batch"]),
                (fit, ["pilot", "fit", "infer", "validate"]),
                (predict, ["infer"]),
            ]:
                for name in names:
                    guard.hook(group, name)
            if opt.stage == "train":
                worker, args = fit, TRAIN.copy()
                args[args.index("--train-batch") + 1] = str(opt.train_batch)
            else:
                from simv4_pi_select import locked

                selected = locked(("so101",))["so101"]["selected"]
                worker, args = predict, [*TEST, "--policy", selected]
            sys.argv = [
                str(Path(worker.__file__).relative_to(ROOT)),
                *args,
                "--stop-at-utc",
                opt.stop_at_utc,
            ]
            worker.main()
            state = "complete"
        except Pause as error:
            state, reason = "paused", str(error)
        except SystemExit as error:
            if error.code != 0:
                raise
            state, reason = "paused", "deadline"
        finally:
            info = dict(
                utc=utc(),
                pid=os.getpid(),
                status=state,
                reason=reason,
                stage=opt.stage,
                phase=guard.phase,
                completed=counts(),
                checks=guard.checks,
                min_observed_commit_mib=guard.lowest_commit,
                **stream.memory(),
            )
            write(HERE / "status.json", info)
            print(json.dumps(dict(event="slot_result", **info)), flush=True)
        # При низком commit закрываем worker без дополнительных операций.
        if state == "complete":
            note("preserved", primary_files=verify())


def self_test():
    # Имитируем смену запаса на контролируемом объекте, без импорта модели или доступа к GPU.
    class Sample:
        commit = 5000

        @classmethod
        def memory(cls):
            return dict(commit_mib=cls.commit, free_mib=8000)

        @staticmethod
        def guard(amount):
            assert amount >= 0

    HERE.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        folder = Path(tmp)
        sample = Sample()
        budget = Budget(sample, folder)

        def blocked(call):
            try:
                call()
            except Pause:
                return True
            return False

        assert not blocked(lambda: budget.check(900, startup=True))
        Sample.commit = START - 1
        assert blocked(lambda: budget.check(900, startup=True))
        Sample.commit = 2250 + 230 - 1
        assert blocked(lambda: budget.before("train"))
        Sample.commit += 1
        assert not blocked(lambda: budget.before("train"))
        signal("after-block", folder)
        assert not blocked(lambda: budget.check(100))
        dummy = folder / "sim-key-t3/train-features"
        dummy.mkdir(parents=True)
        (dummy / "0000.npz").write_bytes(b"saved")
        (dummy / "0001.part").write_bytes(b"incomplete")
        assert blocked(lambda: budget.before("train"))
        assert counts(folder / "sim-key-t3")["train"] == 1
        signal("run", folder)
        budget.before("train")
        signal("immediate", folder)
        assert blocked(lambda: budget.check(1))
        signal("run", folder)
        Sample.commit = RESERVE - 1
        assert blocked(lambda: budget.check(0))
        assert "torch" not in sys.modules
        note("self_test_passed", checks=budget.checks, torch_loaded=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "verify", "self-test", "status", "pause", "pause-now", "train", "test"),
    )
    parser.add_argument("--stop-at-utc")
    parser.add_argument(
        "--train-batch",
        choices=(1, 2, 3),
        type=int,
        default=3,
        help="Изменение размера тренировочного батча только при нехватке памяти",
    )
    parser.add_argument("--resume", action="store_true")
    opt = parser.parse_args()
    if opt.stage in ("train", "test"):
        if not opt.stop_at_utc:
            parser.error("Укажите согласованное время завершения в UTC")
        run(opt)
    elif opt.stage in ("pause", "pause-now"):
        signal("after-block" if opt.stage == "pause" else "immediate")
        note("requested", command=request())
    elif opt.stage == "status":
        status = HERE / "status.json"
        note(
            "status",
            current=read(status) if status.exists() else None,
            request=request(),
            completed=counts(),
        )
    elif opt.stage == "prepare":
        prepare()
    elif opt.stage == "verify":
        note("primary_check", files=verify())
    else:
        self_test()


if __name__ == "__main__":
    main()
