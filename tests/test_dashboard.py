"""Test della raccolta dati della dashboard."""
import json

from dashboard import collect, summarize


def _row(t, outcome, role="train"):
    return json.dumps({"time": t, "role": role, "outcome": outcome, "share": 0.5, "map_seed": 1, "turn": 9})


def test_summary_does_not_count_points_as_wins():
    got = summarize([json.loads(_row(1, o)) for o in ("win", "ahead", "loss", "behind")])
    assert got["win_rate"] == 0.25 and got["ahead"] == 1


def test_collect_empty(tmp_path):
    assert collect(tmp_path)["games"] == []


def test_collect_skips_partial_files(tmp_path):
    (tmp_path / "game_train_0.json").write_text('{"tag": "tr')
    (tmp_path / "game_train_1.json").write_text('{"tag": "train_1"}')
    (tmp_path / "results_train_0.jsonl").write_text(_row(2, "win") + "\n" + '{"time":')
    (tmp_path / "results_eval_0.jsonl").write_text(_row(1, "loss", "eval") + "\n")
    got = collect(tmp_path)
    assert [g["tag"] for g in got["games"]] == ["train_1"]
    assert got["summary"]["train"]["win"] == 1 and got["summary"]["eval"]["loss"] == 1
    assert [r["role"] for r in got["recent"]] == ["train", "eval"]


def test_collect_decisions_joins_restarts_and_skips_broken_files(tmp_path):
    from dashboard import collect_decisions
    assert collect_decisions(tmp_path / "assente") == {"rl": [], "domain": None, "evaluations": []}
    rows = [(1, 64, 0.5), (2, 128, 0.25), (1, 64, 0.75)]
    (tmp_path / "rl_log_civ.jsonl").write_text(
        "\n".join(json.dumps({"iteration": i, "games": g, "win_rate": w}) for i, g, w in rows) + "\n{rotto")
    (tmp_path / "eval_rl.json").write_text(json.dumps({"1": {"won": True}, "2": {"won": False}}))
    (tmp_path / "eval_rotto.json").write_text("{")
    state = collect_decisions(tmp_path)
    assert state["domain"] == "civ"
    assert [r["games"] for r in state["rl"]] == [64, 128, 192]
    assert [(e["label"], e["n"], e["won"], e["win_rate"]) for e in state["evaluations"]] == [("rl", 2, 1, 0.5)]
