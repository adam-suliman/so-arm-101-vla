"""Сводная проверка всех переносов и сравнение с SmolVLA на тех же кадрах."""

import csv

from simv4_pi_select import DESC, REPLAY, ROOT, digest, read, replay, seal


def main():
    protocol = read(DESC / "sector24-protocol.json")
    primary = read(DESC / "sector24-results.json")
    smol = REPLAY / "s-sector-key4"
    smol_input = read(smol / "predictions.json")
    assert smol_input["args"]["checkpoint"] == "key4" and smol_input["args"]["vision"] == "rgb"
    assert (
        smol_input["inputs_sha256"]
        == protocol["test_sha256"]
        == digest(REPLAY / "sector24/input.npz")
    )
    trained = REPLAY / "key4"
    assert smol_input["checkpoint_sha256"] == read(trained / "result.json")["weights_sha256"]
    assert digest(trained / "best.safetensors") == smol_input["checkpoint_sha256"]
    info = read(trained / "info.json")
    assert info["training"] == read(REPLAY / "keyset4/index.json")["sets"]["train"]["count"]
    supplement = replay(smol / "actions.npz", "sector")
    assert (ROOT / supplement["engine"]).name == "sect-smol4"
    all_rows = {"SmolVLA/key4": supplement, **primary}
    initial = supplement["initial_sha256"]
    env = read(REPLAY / "sect-smol4/run.json")
    for name, row in all_rows.items():
        run = ROOT / row["engine"]
        assert row["initial_sha256"] == initial
        assert row["initial_max_diff_deg"] == [0.0] * 6
        assert digest(run / "episodes.jsonl") == row["rows_sha256"]
        assert digest(ROOT / row["source"]) == row["source_sha256"]
        trial = read(run / "run.json")
        assert all(trial[k] == env[k] for k in ("cases", "hash", "cell", "setup", "hz"))
        assert all(
            trial["files"][k] == env["files"][k]
            for k in ("src/simv4_action.py", "src/simv4_score.py")
        )
        assert (
            trial["args"]["mode"] == "external"
            and trial["args"].get("handoff", "sector24") == "sector24"
        )
    extra = dict(
        training_windows_pi=57,
        training_episodes_pi=19,
        smol_keyset4_training_examples=info["training"],
        smol_keyset4_validation_examples=info["validation"],
        smol_checkpoint=smol_input["checkpoint_sha256"],
        smol_runner=smol_input["args"],
        matched_input_sha256=protocol["test_sha256"],
        initial_state_sha256=initial,
        cases_sha256=env["hash"],
        fixed_goal_xy_m=env["cell"]["goal_center_xy_m"],
        primary_records_sha256=digest(DESC / "sector24-results.json"),
        trials=all_rows,
    )
    seal(DESC / "sector24-comparison.json", extra)
    fields = ("n", "contact", "lift", "release", "success", "full", "success_rate")
    with (DESC / "sector24-comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", *fields, "full_rate", "wilson95_low", "wilson95_high", "engine"])
        for name, row in all_rows.items():
            writer.writerow(
                [
                    name,
                    *[row[k] for k in fields],
                    row["full"] / row["n"],
                    *row["wilson_95"],
                    row["engine"],
                ]
            )
    with (DESC / "sector24-by-scene.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", *all_rows])
        for i, trial in enumerate(env["cases"]):
            writer.writerow([trial["id"], *[row["outcomes"][i] for row in all_rows.values()]])
    print("CHECKED", len(all_rows), "x", len(env["cases"]), "episodes", initial)


if __name__ == "__main__":
    main()
