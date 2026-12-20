"""Player-specific competing outcomes on the archived Player simulator."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, softmax
from bayespesissim.config import MODEL, REPLAY, matches
from .event_study import run
from .joker_decisions import Decisions
from .metrics import binary
from .second import synchronized
from .turns import HALF

MODELS = ["Player", "Reach", "AvoidOut", "AvoidWound"]
TRAITS = ["reach", "avoid_out", "avoid_wound"]


def actors(actions, people, batter):
    """Match movement labels to actors. A foul marker can precede the actual out."""
    labels = [s for s in str(actions).split("|") if s not in ("laiton", "skip", "technical", "")]
    ids = str(people).split(",")
    if len(labels) != len(ids) or pd.isna(batter) or not all(i.isdigit() for i in ids):
        return False, False, True
    own = [l for l, i in zip(labels, ids) if int(i) == batter]
    return any(s.startswith("paloi") for s in own), "haavoittui" in own, False


def evidence(out):
    a = pd.read_parquet(out.source(MODEL / "states.parquet"))
    a = a[(a.period < 2) & ~a.game_id.isin([76284, 76412])].copy()
    keys = HALF + ["appearance"]
    files = []
    for f in sorted((REPLAY / "plays").glob("*.parquet")):
        if f.name[:4] in set(map(str, range(2021, 2027))):
            files.append(
                pd.read_parquet(
                    out.source(f),
                    columns=keys + ["batter", "first_after", "actions", "actors", "outs_added"],
                )
            )
    p = pd.concat(files, ignore_index=True)
    p = p[p.game_id.isin(a.game_id) & (p.period < 2)].copy()
    p["reach"] = p.batter.eq(p.first_after) & p.batter.notna()
    event = p[(p.outs_added > 0) | p.actions.str.contains("haavoittui|paloi", na=False)].copy()
    event[["own_out", "own_wound", "unclear"]] = [
        actors(x.actions, x.actors, x.batter) for x in event.itertuples()
    ]
    z = a.join(p.groupby(keys).reach.max(), on=keys, validate="1:1")
    if z.reach.isna().any():
        raise ValueError("Missing linked appearances")
    for col in ["own_out", "own_wound", "unclear"]:
        z[col] = z.set_index(keys).index.isin(pd.MultiIndex.from_frame(event.loc[event[col], keys]))
    z["conflict"] = z.own_out & z.own_wound
    z["valid"] = ~(z.conflict | z.unclear) & z.batter.notna()
    z["label"] = np.select([z.reach, z.own_out, z.own_wound], [0, 1, 2], 3)
    z["context"] = z.s * 12 + z.slot.astype(int) - 1
    return z


def posterior(n, y, p):
    """Integrate a shared ability scale and individual logit effects on grids."""
    nodes = np.linspace(-2, 2, 161)
    scales = np.array([0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7])
    prior = -0.5 * (nodes[None, :] / scales[:, None]) ** 2
    prior -= logsumexp(prior, axis=1, keepdims=True)
    eta = logit(p)[:, None] + nodes
    ll = y[:, None] * nodes - n @ np.logaddexp(0, eta)
    ll -= ll.max(axis=1, keepdims=True)
    marginal = np.log(np.exp(ll) @ np.exp(prior.T))
    scale_prob = softmax(marginal.sum(axis=0))
    prob = np.zeros_like(ll)
    for k, w in enumerate(scale_prob):
        prob += w * softmax(ll + prior[k], axis=1)
    return prob @ expit(eta.T), float(scale_prob @ scales)


def distribution(p):
    """Reach, own out, own wound, other. Keep each earlier split unchanged."""
    reach, safe, healthy = np.moveaxis(p, -1, 0)
    return np.stack(
        [
            reach,
            (1 - reach) * (1 - safe),
            (1 - reach) * safe * (1 - healthy),
            (1 - reach) * safe * healthy,
        ],
        axis=-1,
    )


def ability(train, year):
    players, ix = np.unique(train.batter, return_inverse=True)
    rates = []
    contexts = []
    info = []
    for j, key in enumerate(TRAITS):
        mask = train.label.to_numpy() >= j
        success = (train.label.to_numpy() == j) if j == 0 else (train.label.to_numpy() > j)
        count = np.zeros((len(players), 288))
        np.add.at(count, (ix[mask], train.context.to_numpy()[mask]), 1)
        hits = np.bincount(ix[mask & success], minlength=len(players))
        total = count.sum(0).reshape(24, 12)
        yes = np.bincount(train.context[mask & success], minlength=288).reshape(24, 12)
        state = (yes.sum(1) + 0.5) / (total.sum(1) + 1)
        background = ((yes + 40 * state[:, None]) / (total + 40)).ravel()
        estimates, scale = posterior(count, hits, background)
        estimates[count.sum(1) == 0] = background
        rates.append(np.vstack([estimates, background]))
        contexts.append(background)
        info.append(
            dict(
                year=year,
                trait=key,
                scale=scale,
                opportunities=mask.sum(),
                players=(count.sum(1) > 0).sum(),
                under50=((count.sum(1) > 0) & (count.sum(1) < 50)).sum(),
            )
        )
    return pd.Index(players), np.stack(rates, -1), np.stack(contexts, -1), info


def mixture(train):
    """Probability of each batter outcome given role, state and joint destination."""
    a = np.zeros((4, 24, 125, 4))
    np.add.at(
        a, ((train.slot.astype(int) - 1) // 3, train.s, train.runs * 25 + train.t, train.label), 1
    )
    pool = a.sum(0)
    pool /= np.maximum(1, pool.sum(-1, keepdims=True))
    a += 15 * pool
    return a / np.maximum(1, a.sum(-1, keepdims=True))


def factors(ids, players, rates, bg, mix, stage):
    """Integrate latent outcomes and normalize the rejection sampler by state."""
    result = np.empty((*ids.shape, 24, 125), np.float32)
    for slot in range(12):
        ctx = np.arange(24) * 12 + slot
        unique, inv = np.unique(ids[:, :, slot], return_inverse=True)
        p = rates[players.get_indexer(unique)][:, ctx].copy()
        p[:, :, stage:] = bg[ctx, stage:]
        ratio = distribution(p) / distribution(bg[ctx])
        m = mix[slot // 3]
        f = np.einsum("usc,sic->usi", ratio, m)
        f[:, m.sum(-1) == 0] = 1.0
        f /= f.max(axis=2, keepdims=True)
        result[:, :, slot] = f[inv.reshape(ids.shape[:2])]
    if not np.isfinite(result).all() or result.min() <= 0:
        raise ValueError("Invalid batter acceptance weights")
    return result


class Hitters(Decisions):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(reference="Player", change="Hierarchical batter outcomes")
        self.data = evidence(self.out)
        self.hyper = []
        self.scores = []
        self.out.write(
            "labels",
            self.data.groupby("year")
            .agg(
                n=("s", "size"),
                reach=("reach", "sum"),
                own_out=("own_out", "sum"),
                own_wound=("own_wound", "sum"),
                conflict=("conflict", "sum"),
                unclear=("unclear", "sum"),
                valid=("valid", "sum"),
            )
            .reset_index(),
        )
        return result

    def prepare(self, year):
        self.build(year)
        games = matches().loc[self.order[year]]
        keys = list(zip(np.repeat(games.index, 2), games[["raw_home", "raw_away"]].values.ravel()))
        self.ids = self.line.loc[keys, [str(i) for i in range(1, 13)]].to_numpy().reshape(-1, 2, 12)
        a = self.data[self.data.valid]
        train = a[(a.year < year) & a.usable]
        self.players, self.rates_by_player, self.bg, params = ability(train, year)
        self.mix = mixture(train)
        self.hyper.extend(params)
        test = a[(a.year == year) & a.game_id.isin(games.index)].copy()
        team = pd.MultiIndex.from_tuples(keys).get_indexer(
            pd.MultiIndex.from_frame(test[["game_id", "offense"]])
        )
        if (team < 0).any():
            raise ValueError("Unmatched teams")
        starter = self.ids.reshape(-1, 12)[team, test.slot.astype(int) - 1]
        test = test[test.batter == starter]
        for j, key in enumerate(TRAITS):
            part = test[test.label >= j]
            y = (part.label == 0 if j == 0 else part.label > j).astype(int).to_numpy()
            i = self.players.get_indexer(part.batter)
            for name, p in [
                ("Context", self.bg[part.context, j]),
                ("Bayes", self.rates_by_player[i, part.context, j]),
            ]:
                self.scores.append(
                    dict(year=year, trait=key, method=name, unseen=(i < 0).sum(), **binary(y, p)[0])
                )

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.prepare(year)
            skills = (
                None
                if name == "Player"
                else factors(
                    self.ids,
                    self.players,
                    self.rates_by_player,
                    self.bg,
                    self.mix,
                    MODELS.index(name),
                )
            )
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(
                n, seed, *args, target=4, choices=choices, audit=2, skills=skills
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            np.savez(self.out.folder / f"{year}_{name}.npz", ids=self.order[year], counts=slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


if __name__ == "__main__":
    d = Hitters("HitterAudit")
    run(MODELS, 10000, 42, "HitterSim", d.rates, 2005, target_base=3, policy=d.selector)
    d.out.write("hyper", d.hyper)
    d.out.write("direct", d.scores)
    d.out.finish("Chronological hierarchical batter outcomes.")
