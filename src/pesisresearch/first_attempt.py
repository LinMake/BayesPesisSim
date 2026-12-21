"""Separate recorded first-to-second attempts from conditional success."""
import numpy as np
import pandas as pd
from scipy.special import expit
from .joint_matches import JointMatches, ROOT, completed, joint, values
from .metrics import binary
from .runner_seeds import replicate

ATTEMPTS = ["TryContext", "TryBatter", "TryRunner", "TryPitcher"]
MODELS = ["Runner1", "SuccessOnly", *ATTEMPTS, "JointSuccess"]


def opportunities(data):
    # Same tag as the transition kernel. Absence of credit is not a failed advance.
    d = data.loc[data.period.lt(2)].copy()
    if not (d.label.isin([0, 1, 2]) & d.confirmed.eq(d.label.lt(2))).all():
        raise ValueError("Inconsistent recorded attempts")
    if d[joint.FIELDS].isna().any().any() or d.duplicated(joint.KEYS).any():
        raise ValueError("Missing identity or duplicate opportunity")
    d["ctx"] = 12 * d.outs + d.slot - 1
    d["outcome"] = d.confirmed.astype(int)
    return d


def probabilities(model, ids, arms):
    """Game, side, batter slot, outs, runner slot (12 = unknown)."""
    ctx = values(model, "ctx", np.arange(36)).reshape(3, 12).T
    eta = np.broadcast_to(
        model["intercept"] + ctx[..., None], (*ids.shape, 3, 13)
    ).copy()
    if "batter" in model["fields"]:
        eta += values(model, "batter", ids)[..., None, None]
    if "runner" in model["fields"]:
        runner = np.pad(values(model, "runner", ids), ((0, 0), (0, 0), (0, 1)))
        eta += runner[:, :, None, None, :]
    if "pitcher" in model["fields"]:
        eta += values(model, "pitcher", arms)[:, :, None, None, None]
    return expit(eta).reshape(*ids.shape, 39)


class Attempts(JointMatches):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(reference=methods[0], change="Recorded attempt and success")
        source = completed(ROOT, "opportunity") / "opportunities.parquet"
        self.tags = opportunities(pd.read_parquet(out.source(source)))
        self.out.write("labels", self.tags.groupby("year").agg(
            n=("label", "size"), confirmed=("confirmed", "sum"), missing=("missing", "sum"),
            multiple=("multiple", "sum"), pickoff=("pickoff", "sum"),
            mismatch=("identity_error", "sum")
        ).reset_index())
        self.diagnostics = []
        return result

    def prepare(self, year):
        super().prepare(year)
        train = self.tags[self.tags.year < year]
        test = self.tags[self.tags.year == year]
        if train.date.max() >= test.date.min() or set(train.game_id).intersection(test.game_id):
            raise ValueError("Opportunity history overlap")
        self.fits = {}
        for task in ("attempt", "success"):
            past, observed = train, test
            if task == "success":
                past = train[train.confirmed].assign(outcome=lambda d: d.label)
                observed = test[test.confirmed].assign(outcome=lambda d: d.label)
            for i, stage in enumerate(ATTEMPTS):
                model = joint.fit(past, fields=joint.FIELDS[:i])
                if task == "attempt":
                    self.fits[stage] = model
                elif i == 3:
                    self.fits["JointSuccess"] = model
                # Conditional diagnostics only. Realized runners never enter match forecasts.
                pred = joint.predict(model, observed)
                self.diagnostics.append(dict(
                    year=year, task=task, fields=i, train=len(past), gradient=model["gradient"],
                    **binary(observed.outcome, pred)[0]
                ))
        self.out.write("conditional", self.diagnostics)

    def matchup_table(self, name):
        base = super().matchup_table("Runner1")
        if name == "Runner1":
            return base
        result = np.zeros((*base.shape[:-1], 91))
        result[..., :13] = base
        first = result[:, :, 0]
        # Move the runner's shift from whole-transition acceptance to HB3 success odds.
        first[..., :13] = 0
        first[..., 13:52] = -np.tile(np.exp(-base[:, :, 0]), 3)
        first[..., 52:] = -1
        if name != "SuccessOnly":
            if name == "JointSuccess":
                first[..., 13:52] = probabilities(self.fits[name], self.ids, self.pitchers)
                name = "TryPitcher"
            first[..., 52:] = probabilities(self.fits[name], self.ids, self.pitchers)
        if not np.isfinite(result).all():
            raise ValueError("Invalid first-base intervention")
        return result


if __name__ == "__main__":
    import argparse
    from .runner_seeds import SEEDS

    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true", help="Repeat the batter contrast")
    if parser.parse_args().replicate:
        for index in SEEDS:
            replicate(Attempts, ATTEMPTS[:2], "FirstAttempt", index, separate=True)
    else:
        replicate(Attempts, MODELS, "FirstAttempt", 0, separate=True)
