"""Chronological joint-ability experiments on the tracked simulator."""
import numpy as np
import pandas as pd
from scipy.special import expit
from bayespesissim.config import OUTPUT
from . import joint_advance as joint
from .archive import completed
from .runner_tracking import RunnerTracking, read_rows, coverage
from .hitter import factors, run, synchronized

# Each edge changes one runner estimate, one proposal, or one participant block.
MODELS = [
    "TrackRun2",
    "Runner1",
    "Runner2",
    "FirstJoint",
    "Bat2",
    "Players12",
    "Runner3",
    "Bat3",
    "Players123",
    "Defense1",
    "Defense12",
    "Defense123",
]
PARENTS = dict(zip(MODELS[1:], MODELS))
ROOT = OUTPUT / "research"


def values(model, field, ids):
    """Prior mean for an unobserved player or club."""
    return model["coef"][field].reindex(ids.ravel()).fillna(0.0).to_numpy().reshape(ids.shape)


def components(model, ids, arms, opponents):
    """Positive effects always favour offense, including the opponent coefficients."""
    batter = values(model, "batter", ids)[..., None]
    runner = np.pad(values(model, "runner", ids), ((0, 0), (0, 0), (0, 1)))[:, :, None, :]
    pitcher = values(model, "pitcher", arms)[:, :, None, None]
    if "opp" in model["fields"]:
        pitcher = pitcher + values(model, "opp", opponents)[:, :, None, None]
    return runner, batter, pitcher


def table(name, baseline, models, ids, arms, opponents):
    """First base uses conditional success probabilities; others tilt joint transitions."""
    stage = MODELS.index(name)
    if stage == 0:
        return baseline
    direct = stage >= 3
    result = np.zeros((*ids.shape[:2], 3, 12, 52 if direct else 13))
    result[..., :13] = baseline
    for b in range(3):
        if stage < [1, 2, 6][b]:
            continue
        model = models[b, stage >= 9 + b]
        runner, bat, arm = components(model, ids, arms, opponents)
        if b == 0 and direct:
            # Replace HB3 here, including its pitcher and defense terms. No
            # second runner adjustment after sampling the conditional event.
            result[:, :, 0, :, :13] = 0
            ctx = model["intercept"] + values(model, "ctx", np.arange(36)).reshape(3, 12)
            for outs in range(3):
                start = 13 * (1 + outs)
                result[:, :, 0, :, start : start + 13] = expit(
                    ctx[outs, :, None] + runner + bat + arm
                )
        else:
            shift = runner
            if b and stage >= 4 + 3 * (b - 1):
                shift = shift + bat
            if b and stage >= 5 + 3 * (b - 1):
                shift = shift + arm
            result[:, :, b, :, :13] = shift
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite matchup")
    return result


class JointMatches(RunnerTracking):
    offset = 0

    def simulation_inputs(self, year, args):
        return args

    def rule_options(self, name):
        return {}

    def record_slots(self, year, name, slots):
        self.coverage.extend(coverage(slots, year, name))

    def matchup_table(self, name):
        return table(name, self.tilt("Run2"), self.models, self.ids, self.pitchers, self.opponents)

    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(
            reference=MODELS[0], change="Joint MAP effects with sampled identities"
        )
        records = pd.read_parquet(
            out.source(completed(ROOT, "RunnerOutcomes") / "outcomes.parquet")
        )
        if "normalized" not in records or not records.normalized.any():
            raise ValueError("Run normalized runner_outcomes last")
        self.training, _ = joint.adapt(records)
        self.sides = q.drop_duplicates(["game_id", "home"]).set_index(["game_id", "home"])
        self.estimates = []
        return result

    def prepare(self, year):
        super().prepare(year)

        def aligned(field):
            v = (
                self.sides[field]
                .unstack()
                .reindex(index=self.order[year], columns=[True, False])
                .to_numpy()
            )
            if pd.isna(v).any():
                raise ValueError("Missing opponent")
            return v

        self.pitchers = aligned("pitcher")
        self.opponents = aligned("opp")
        self.models = {}
        for b in range(3):
            train = self.training[(self.training.origin == b + 1) & (self.training.year < year)]
            if set(train.game_id).intersection(self.order[year]):
                raise ValueError("Training overlap")
            for defense in [False, True]:
                model = joint.fit(train, fields=joint.FIELDS[: 3 + int(defense)])
                self.models[b, defense] = model
                self.estimates.append(
                    dict(
                        year=year,
                        origin=b + 1,
                        defense=defense,
                        last_year=int(train.year.max()),
                        n=len(train),
                        gradient=model["gradient"],
                        iterations=model["iterations"],
                        **{k + "_sd": float(v.std()) for k, v in model["coef"].items()}
                    )
                )
        self.skills = factors(self.ids, self.players, self.rates_by_player, self.bg, self.mix, 1)

    def selector(self, name):
        def simulate(n, seed, *args):
            year = seed - 42
            if self.year != year:
                self.prepare(year)
            effects = self.matchup_table(name)
            choices = self.tables["Player"].cumsum(-1).reshape(-1, 2, 192, 9, 3)
            scores, slots = synchronized(
                n,
                seed,
                *self.simulation_inputs(year, args),
                target=4,
                offset=self.offset,
                choices=choices,
                audit=2,
                skills=self.skills,
                matchups=effects,
                tracking=self.lookup(year),
                **self.rule_options(name),
            )
            np.testing.assert_allclose(slots[:, :, :, 33:57].sum((2, 3)), scores[:, 1:3])
            self.record_slots(year, name, slots)
            return scores, np.ascontiguousarray(slots[:, :, :, :3])

        return simulate


def main():
    source = completed(ROOT, "RunnerMovements") / "rows.csv"
    d = JointMatches(read_rows(source), "JointMatchAudit")
    d.out.source(source)
    run(MODELS, 10000, 42, "JointMatchSim", d.rates, 2005, target_base=3, policy=d.selector)
    d.out.write("estimates", d.estimates)
    d.out.write("coverage", d.coverage)
    d.out.finish("Preseason joint player and team effects.")


if __name__ == "__main__":
    main()
