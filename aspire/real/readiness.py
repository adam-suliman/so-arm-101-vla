"""Exercise the workcell's IK and two detectors on the checked-in demo. No USB."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from brain import Brain
from home import validate
from observer import bbox
from stand import a, calibration, cv2, np
from vision import yolo
from bench_cap.contract import MAX_VIEWS
from replay import DATA, episode


def check_geometry(root, record):
    from run import scan_views
    from skills import BASELINE, Skill

    a.insist(len(scan_views("visible")) <= MAX_VIEWS, "Слишком много ракурсов для каталога CAP")
    reference = Skill("reference", BASELINE)
    state = next(r["state"] for r in record["steps"] if r["program"] == "pick")
    a.insist(state["skill"]["sha256"] == reference.sha, "Другая версия базового навыка")
    brain = Brain(root)
    a.insist(
        brain.decide("start", safe=True, free=True, view=True) == "observe",
        "Ошибка локальной программы",
    )
    model = a.SO101Kinematics()
    cal = calibration()
    goal = np.array(state["telemetry"]["goal"])
    phases, path, withdraw, _ = a.capture(model, goal, record["pickup"], cal, area="visible")
    end = a.act(phases[-1][1])
    _, back = validate(model, end, end + np.array([-0.4, 4.13, 2.5, -0.5, -0.3, -0.4]), cal)
    a.insist(
        phases[-1][0] == "retreat"
        and len(withdraw) > 0
        and len(back) > 0
        and len(path) == state["plan"]["ticks"],
        "План отличается от контрольного эпизода",
    )
    print("OK · захват", len(path), "тактов · выход", len(withdraw), "· возврат", len(back))


def check_vision(root):
    durations = []
    with ExitStack() as stack:
        workers = []
        for i in range(2):
            work = root / f"worker-{i}"
            work.mkdir()
            workers.append(yolo(stack, work)[0])
        for number, visible in [(3, True), (5, False), (7, False), (9, True)]:
            name = f"{number:03}-0.jpg"
            frame = cv2.imread(str(DATA / "frames" / name))
            a.insist(frame is not None, "Не прочитан кадр " + name)
            for detector in workers:
                start = perf_counter()
                boxes = a.detect(detector, frame)["boxes"]
                durations.append((perf_counter() - start) * 1000)
                a.insist(
                    (bbox(frame, boxes) is not None) == visible,
                    "Контрольное распознавание не совпадает на " + name,
                )
    print(f"OK · два процесса YOLO · 4 ракурса · медиана {np.median(durations):.1f} мс")


def check():
    with TemporaryDirectory(prefix="so101-ready-") as tmp:
        check_geometry(Path(tmp), episode())
        check_vision(Path(tmp))
