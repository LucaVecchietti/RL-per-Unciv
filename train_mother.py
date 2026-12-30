"""
Insegna alla rete madre a votare, dai confronti di record_trials.py: python train_mother.py --agent civ.pt,city.pt --trials madre --out madre

Prima misura su partite mai viste se il voto indovina quali scelte erano migliori (a turno, un gruppo di partite resta da parte);
poi addestra la rete finale su tutte.
"""

import argparse
import pickle
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
import torch
import yaml

from src.agents.decision_policy import DecisionPolicy
from src.agents.mother import Mother, Question
from train_decision_rl import restore, unpack


class Trials(NamedTuple):
    """Confronti di tutti gli ambiti, già elaborati dalle reti che giocano: restano solo le due opzioni confrontate."""

    domain: torch.Tensor
    situation: torch.Tensor
    options: torch.Tensor    # (n, 2, caratteristiche): quella presa dalla rete, poi l'alternativa
    recent: torch.Tensor
    gain: torch.Tensor       # (n, scalini), o (n,) se è uno solo: vittoria stimata con l'alternativa meno quella con la scelta della rete; NaN = non misurata
    lesson: torch.Tensor     # come `gain`, ma rispetto alla media delle copie dello stesso punto: meno caso, si usa per imparare (vedi `lessons`)
    preference: torch.Tensor # quanto la rete preferiva l'alternativa (negativo)
    game: torch.Tensor


def chance(measure: dict, domains: Sequence[str]) -> float:
    """Probabilità di vittoria di una situazione misurata: l'esito se la partita è finita, altrimenti la media delle stime di `domains`."""
    return float(measure["won"]) if measure["ended"] else float(np.mean([measure["values"][d] for d in domains]))


def gain(baseline: dict, changed: dict) -> Optional[float]:
    """Quanto l'alternativa ha cambiato la vittoria stimata; None se le due situazioni non hanno stime dello stesso ambito."""
    sides = [set(m["values"]) for m in (baseline, changed) if not m["ended"]]
    domains = sorted(set.intersection(*sides)) if sides else []
    if sides and not domains:
        return None
    return chance(changed, domains) - chance(baseline, domains)


def lessons(gains: Sequence[float]) -> list[float]:
    """
    Guadagni dei confronti nati dallo stesso punto, riferiti alla media delle altre copie (riferimento compreso, che vale 0).

    Una sola scelta di solito cambia poco: le altre copie sono quasi altrettanti riferimenti, e la fortuna di uno solo pesa meno.
    La media contiene però anche l'effetto delle altre alternative: per giudicare il voto si usano i guadagni originali.
    """
    total = sum(gains)
    return [g - (total - g) / len(gains) for g in gains]


def staircase(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """`lessons` scalino per scalino; i valori NaN (scalino non misurato) restano NaN e non contano per gli altri."""
    result = [[float("nan")] * len(row) for row in points]
    for column in range(len(points[0])):
        known = [i for i, row in enumerate(points) if not np.isnan(row[column])]
        for i, lesson in zip(known, lessons([points[i][column] for i in known])):
            result[i][column] = lesson
    return result


@torch.no_grad()
def prepare(mother: Mother, policies: dict[str, DecisionPolicy], paths: Sequence[Path], horizons: Sequence[int], length: int) -> Trials:
    """Legge i file dei confronti, uno per partita."""
    parts: list[Trials] = []
    for number, path in enumerate(paths):
        packed, views, *_ = pickle.loads(path.read_bytes())
        points: dict[int, list[tuple[dict, list[float]]]] = {}
        for trial in unpack(packed):
            steps = [gain(trial["baseline"][h], trial["changed"][h]) if h in trial["baseline"] and h in trial["changed"] else None for h in horizons]
            if any(value is not None for value in steps):
                values = [float("nan") if value is None else value for value in steps]
                points.setdefault(id(trial["baseline"]), []).append((trial, values))  # stesso punto = stesso riferimento
        rows = [(*pair, lesson) for point in points.values() for pair, lesson in zip(point, staircase([values for _, values in point]))]
        for trial, values, lesson in rows:
            policy = policies[trial["domain"]]
            encoded = restore(trial["encoded"], views)
            question = mother.ask(policy, [encoded], mother.remember(trial["recent"], length)[None])
            pair = torch.tensor([trial["action"], trial["other"]])
            scores = policy.scorer[2](question.options[0, pair])[:, 0]
            parts.append(Trials(question.domain, question.situation, question.options[:, pair], question.recent,
                                torch.tensor([values]), torch.tensor([lesson]), (scores[1] - scores[0])[None], torch.tensor([number])))
    return Trials(*(torch.cat(column).float() if column[0].is_floating_point() else torch.cat(column) for column in zip(*parts)))


def votes(mother: Mother, trials: Trials, index: torch.Tensor) -> torch.Tensor:
    """Voto dell'alternativa meno quello della scelta della rete."""
    return foresee(mother, trials, index).mean(1)


def foresee(mother: Mother, trials: Trials, index: torch.Tensor) -> torch.Tensor:
    """(n, scalini): come `votes`, ma scalino per scalino."""
    result = torch.zeros(len(index), len(mother.scale))
    for number in trials.domain[index].unique():
        where = (trials.domain[index] == number).nonzero()[:, 0]
        rows = index[where]
        scores = mother.foresee(Question(trials.domain[rows], trials.situation[rows], trials.options[rows], trials.recent[rows]))
        result = result.index_put((where,), scores[:, 1] - scores[:, 0])
    return result


def fit(mother: Mother, trials: Trials, train: torch.Tensor, valid: Optional[torch.Tensor], hyper: dict, epochs: Optional[int] = None) -> int:
    """
    Addestra `mother` su `train`. Con `valid` si ferma quando non migliora più e tiene il momento migliore; senza, fa `epochs` epoche.

    Returns:
        Epoche del momento migliore (0 = era meglio non votare affatto).
    """
    # il voto è in centesimi di probabilità: su scala uno la perdita sarebbe quasi nulla
    target = trials.lesson.reshape(len(trials.lesson), -1).clamp(-hyper["limit"], hyper["limit"]) * 100
    known = ~target.isnan()
    target = target.nan_to_num(0.0)
    # ogni scalino pesa uguale: senza dividere per l'ampiezza tipica, i più lontani deciderebbero da soli
    spread = ((target[train] ** 2).sum(0) / known[train].sum(0).clamp(min=1)).sqrt()
    mother.scale.copy_(torch.where(spread > 0, spread, torch.ones_like(spread)))
    target = target / mother.scale

    def error(guess: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return (((guess - target[index]) ** 2) * known[index]).sum() / known[index].sum().clamp(min=1)

    optimizer = torch.optim.AdamW(mother.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])

    @torch.no_grad()
    def loss() -> float:
        mother.eval()
        return error(foresee(mother, trials, valid), valid).item()

    best, chosen, state = float(error(torch.zeros_like(target[valid]), valid)) if valid is not None else 0.0, 0, {k: v.clone() for k, v in mother.state_dict().items()}
    for epoch in range(1, (epochs if epochs is not None else hyper["epochs"]) + 1):
        mother.train()
        for batch in train[torch.randperm(len(train))].split(hyper["batch_size"]):
            optimizer.zero_grad()
            error(foresee(mother, trials, batch), batch).backward()
            optimizer.step()
        if valid is None:
            continue
        if (now := loss()) < best:
            best, chosen, state = now, epoch, {k: v.clone() for k, v in mother.state_dict().items()}
        elif epoch - chosen >= hyper["patience"]:
            break
    if valid is not None:
        mother.load_state_dict(state)
    mother.eval()
    return chosen


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Correlazione tra i ranghi: non dipende dalle poche differenze enormi."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def followed(vote: np.ndarray, real: np.ndarray, game: np.ndarray, share: float) -> tuple[float, float]:
    """
    Guadagno medio (e suo errore, a gruppi di partite) nella quota `share` di confronti in cui il voto spinge di più verso l'alternativa.

    È la prova che conta: sopra zero, dare retta al voto in quei casi migliora la partita.
    """
    top = np.argsort(-vote)[:max(1, round(len(vote) * share))]
    sums = np.array([real[top][game[top] == g].sum() for g in np.unique(game[top])])
    return float(real[top].mean()), float(np.sqrt((( sums - sums.mean()) ** 2).sum()) / len(top)) if len(sums) > 1 else float("nan")


def report(name: str, vote: np.ndarray, preference: np.ndarray, real: np.ndarray, game: np.ndarray) -> None:
    """Una riga di misure sulle partite tenute da parte."""
    tops = "  ".join(f"{share:.0%}: {100 * m:+.2f} ± {100 * e:.2f}" for share in (0.05, 0.1, 0.25) for m, e in [followed(vote, real, game, share)])
    print(f"{name:7} n={len(real):6}  accordo voto {correlation(vote, real):+.3f}  accordo rete {correlation(preference, real):+.3f}  "
          f"alternativa in media {100 * real.mean():+.2f}  seguendo il voto nel {tops}", flush=True)


def main(arguments: Optional[Sequence[str]] = None) -> None:
    """Verifica su partite tenute da parte, poi reti finali in `<save_dir>/mother_<out>_<numero>.pt`."""
    parser = argparse.ArgumentParser(description="Addestra la rete madre")
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--agent", required=True, help="le stesse reti che hanno giocato i confronti")
    parser.add_argument("--trials", default="madre", help="confronti in <data_dir>/trials_<nome>")
    parser.add_argument("--out", default="madre")
    args = parser.parse_args(arguments)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["decision"]
    hyper = cfg["mother"]
    policies = {p.encoder.domain: p for p in (DecisionPolicy.load(Path(path)) for path in args.agent.split(","))}
    names = sorted({Mother.label(kind, option) for p in policies.values() for kind in p.encoder.types for option in p.encoder.index})
    width = next(iter(policies.values())).sizes["hidden"]

    def fresh() -> Mother:
        return Mother(list(policies), names, width, hyper["hidden"], hyper["embedding"], hyper["dropout"], hyper["horizons"])

    paths = sorted((Path(cfg["data_dir"]) / f"trials_{args.trials}").glob("*.pkl"))
    if len(paths) < hyper["folds"]:
        raise SystemExit(f"servono almeno {hyper['folds']} partite, ce ne sono {len(paths)}")
    trials = prepare(fresh(), policies, paths, hyper["horizons"], cfg["trials"]["recent"])
    print(f"{len(trials.gain)} confronti da {len(paths)} partite", flush=True)
    vote, epochs = torch.zeros(len(trials.gain)), []
    for member in range(hyper["members"]):
        torch.manual_seed(member)
        group = torch.randperm(len(paths))[trials.game] % hyper["folds"]
        for fold in range(hyper["folds"]):
            # si ferma guardando un altro gruppo ancora, così quello della misura resta davvero mai visto
            held, stop = group == fold, group == (fold + 1) % hyper["folds"]
            mother = fresh()
            epochs.append(fit(mother, trials, (~held & ~stop).nonzero()[:, 0], stop.nonzero()[:, 0], hyper))
            with torch.no_grad():
                vote[held] += votes(mother, trials, held.nonzero()[:, 0]) / hyper["members"]
    print("epoche:", epochs, flush=True)
    for column, horizon in enumerate(hyper["horizons"]):
        real = trials.gain[:, column]
        known = ~real.isnan()
        if not known.any():
            continue
        print(f"--- giudicato dopo {horizon} turni", flush=True)
        columns = [c[known].numpy() for c in (vote, trials.preference, real, trials.game)]
        report("tutti", *columns)
        for number, domain in enumerate(policies):
            where = (trials.domain[known] == number).numpy()
            if where.any():
                report(domain, *(c[where] for c in columns))
    for member in range(hyper["members"]):
        torch.manual_seed(member)
        final = fresh()
        fit(final, trials, torch.arange(len(trials.gain)), None, hyper, max(1, round(float(np.median(epochs)))))
        final.save(Path(cfg["save_dir"]) / f"mother_{args.out}_{member}.pt")


if __name__ == "__main__":
    main()
