"""Сверка поз обеих рук перед штатным телеуправлением LeRobot 0.6.2."""

from teleop_align import align, AXES
from src.real_ik_health import check_calibrated
from lerobot.configs import parser
from lerobot.scripts.lerobot_teleoperate import (
    TeleoperateConfig,
    make_robot_from_config,
    make_teleoperator_from_config,
    teleoperate,
)


def read_pose(arm):
    bus = arm.bus
    bus.connect()
    try:
        check_calibrated(bus, tuple(AXES), arm.calibration)
        return bus.sync_read("Present_Position", num_retry=2)
    finally:
        bus.disconnect(disable_torque=False)


@parser.wrap()
def start(cfg: TeleoperateConfig):
    leader = make_teleoperator_from_config(cfg.teleop)
    follower = make_robot_from_config(cfg.robot)
    if not cfg.teleop.use_degrees or not cfg.robot.use_degrees:
        raise ValueError("Нужны углы суставов в градусах.")
    if not align(leader, follower):
        return
    source, current = read_pose(leader), read_pose(follower)
    if source.keys() != current.keys() or len(source) != 6:
        raise ValueError("Нужны два набора из шести положений.")
    for joint, target in source.items():
        delta = abs(target - current[joint])
        limit = 12 if joint == "gripper" else 10
        if not delta <= limit:
            raise RuntimeError(
                f"Выровняйте руки и запустите снова. {joint} — "
                f"leader {target:.1f}, follower {current[joint]:.1f}."
            )
        if joint != "gripper":
            cal = follower.calibration[joint]
            half = (cal.range_max - cal.range_min) * 180 / 4095
            if abs(target) > half:
                raise RuntimeError(f"{joint} — цель за пределом калибровки follower.")
    print("Калибровки и начальные позы проверены. Для остановки нажмите Ctrl+C.", flush=True)
    teleoperate(cfg)


if __name__ == "__main__":
    try:
        start()
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"Телеоп остановлен · {exc}") from None
