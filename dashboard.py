"""Pagina locale per seguire le partite della modalità strategica: python dashboard.py"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

_PAGE = Path(__file__).parent / "src" / "dashboard" / "index.html"
_WINDOW = 50


def summarize(rows: list[dict]) -> dict:
    """Riassume gli esiti: vittorie/sconfitte vere separate dalle partite decise ai punti."""
    count = {o: sum(r["outcome"] == o for r in rows) for o in ("win", "loss", "ahead", "behind")}
    n = len(rows)
    return {"n": n, **count, "win_rate": count["win"] / n if n else None,
            "share": sum(r["share"] for r in rows) / n if n else None}


def collect(live_dir: Path, *extra_dirs: Path) -> dict:
    """Legge partite in corso (anche da `extra_dirs`) e risultati, ignorando file incompleti."""
    games, rows = [], []
    for path in sorted(p for folder in (*extra_dirs, live_dir) for p in folder.glob("game_*.json")):
        try:
            games.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    for path in live_dir.glob("results_*.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows = [r for r in rows if r["role"] != "watch"]
    rows.sort(key=lambda r: r["time"])
    by_role: dict[str, list[dict]] = {}
    for row in rows:
        by_role.setdefault(row["role"], []).append(row)
    train = by_role.get("train", [])
    rolling = [{"game": i + 1, **summarize(train[max(0, i + 1 - _WINDOW):i + 1])} for i in range(len(train))]
    step = max(1, len(rolling) // 300)
    return {"games": games, "summary": {role: summarize(r) for role, r in by_role.items()},
            "rolling": rolling[::-1][::step][::-1], "window": _WINDOW, "recent": rows[-12:][::-1]}


def collect_decisions(data_dir: Path) -> dict:
    """Agente completo: andamento dell'ultimo RL e valutazioni (anche in corso), le più recenti prima."""
    rl, evaluations, lines, domain = [], [], [], None
    try:
        latest = max(data_dir.glob("rl_log_*.jsonl"), key=lambda p: p.stat().st_mtime, default=None)
        if latest:
            lines = latest.read_text(encoding="utf-8").splitlines()
            domain = latest.stem.removeprefix("rl_log_")
    except OSError:
        pass
    games, previous = 0, 0
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row["iteration"] == 1:  # ogni avvio ricomincia a contare da zero
            previous = 0
        games, previous = games + row["games"] - previous, row["games"]
        rl.append({"games": games, "win_rate": row["win_rate"]})
    for path in data_dir.glob("eval_*.json"):
        try:
            results = list(json.loads(path.read_text(encoding="utf-8")).values())
            updated = path.stat().st_mtime
        except (OSError, json.JSONDecodeError):
            continue
        won = sum(r["won"] for r in results)
        evaluations.append({"label": path.stem.removeprefix("eval_"), "n": len(results), "won": won,
                            "win_rate": won / len(results) if results else None, "updated": updated})
    evaluations.sort(key=lambda e: e["updated"], reverse=True)
    return {"rl": rl, "domain": domain, "evaluations": evaluations}


def make_handler(live_dir: Path, decisions_dir: Path, decisions_live_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Crea l'handler HTTP (sola lettura) per le cartelle indicate."""

    class Handler(BaseHTTPRequestHandler):
        """Serve la pagina e lo stato JSON."""

        def do_GET(self) -> None:
            """GET / → pagina, GET /api/state → stato."""
            if self.path == "/":
                body, kind = _PAGE.read_bytes(), "text/html; charset=utf-8"
            elif self.path == "/api/state":
                body, kind = json.dumps({**collect(live_dir, decisions_live_dir), "decisions": collect_decisions(decisions_dir)}).encode(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Silenzia il log delle richieste."""

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dashboard locale delle partite")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    directories = [Path(config["strategic"]["live_dir"]), Path(config["decision"]["data_dir"]),
                   Path(config["decision"]["live"]["dir"])]
    print(f"Dashboard: http://localhost:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(*directories)).serve_forever()
