"""Distinguish possible holds, constrained stays and pickoffs on lone-first starts."""
import numpy as np
import pandas as pd
from bayespesissim.config import REPLAY
from .joint_matches import JointMatches, joint, values, ROOT, completed
from .runner_seeds import replicate, SEEDS
from .runner_outcomes import PICKOFF
from .horizon import groups

MODELS = ["TrackRun2", "Runner1", "HoldBatter", "PickPitcher", "PickRunner"]
CLASSES = ["failure", "success", "possible_hold", "pickoff", "constrained", "other"]
COUNTERS = CLASSES + ["starts", "higher", "proposed_attempt", "proposed_success"]


def classify(a, records, plays):
    """The first advancement credit takes precedence over a later removal."""
    keys = joint.KEYS
    cols = keys + ["runner", "resolution", "labels", "third_out", "isolated",
                   "quarantined", "linked", "unaligned", "state_batter", "batters"]
    d = a.merge(records.loc[records.origin.eq(1), cols], on=keys, how="left",
                validate="1:1", suffixes=("", "_record"))
    # Require explicit batter removal, without a terminal foul or technical out.
    p = plays.merge(d.loc[d.resolution.eq("hold"), keys + ["batter"]], on=keys, how="inner")
    p["removed"] = (p.actions.isin(["paloi", "haavoittui"]) &
                    pd.to_numeric(p.actors, errors="coerce").eq(p.batter))
    p["forced"] = p.actions.str.contains("technical|laiton[|]paloi|skip", na=False)
    d = d.merge(p.groupby(keys)[["removed", "forced"]].any().reset_index(),
                on=keys, how="left", validate="1:1")
    ok = (d.period.lt(2) & d.runner.eq(d.runner_record) & d.isolated.eq(True)
          & d.linked.eq(True) & d.quarantined.eq(False) & d.unaligned.eq(False)
          & d.batters.eq(1) & d.batter.eq(d.state_batter) & d.label.eq(2))
    pick = ok & d.resolution.eq("out") & d.labels.isin(
        [PICKOFF + suffix + ";final=0" for suffix in
         ("", " lukkarin toimesta", " ulkopelaajan toimesta")])
    stay = ok & d.resolution.eq("hold") & d.labels.eq(";final=1")
    possible = stay & d.third_out.eq(False) & d.removed.eq(True) & d.forced.eq(False)
    constrained = stay & (d.third_out.eq(True) | d.forced.eq(True))
    conditions = [d.label.eq(0), d.label.eq(1), possible, pick, constrained]
    d["category"] = np.select([x.fillna(False).to_numpy(bool) for x in conditions], range(5), 5)
    d["ctx"] = d.outs * 12 + d.slot - 1
    d["higher"] = (d.runs > 0) | ((d.t & 6) > 0)
    return d


def split_mass(history, extra):
    """Partition the kernel's unconfirmed mass, keeping all original probabilities.

    Given destination, the ability multiplier cancels from the class shares.
    Use exactly the role counts and 120 pooled pseudocounts of credit_tables.
    """
    cdf, slope, confirmed, rate = extra
    raw = np.zeros((4, 3, 6, 125))
    np.add.at(raw, (groups(history), history.outs, history.category,
                    history.runs * 25 + history.t), 1)
    pool = raw.sum(axis=0)
    smoothed = raw + 120 * pool / pool.sum((1, 2), keepdims=True)
    other = smoothed[:, :, 2:]
    total = other.sum(axis=2, keepdims=True)
    shares = np.divide(other, total, out=np.zeros_like(other), where=total > 0)
    residual = np.diff(cdf[:, :, 6:9], axis=-1, prepend=0) * (1-confirmed[:, :, :3, None])
    failed = np.diff(cdf[:, :, :3], axis=-1, prepend=0) - residual
    succeeded = failed + np.diff(slope[:, :, :3], axis=-1, prepend=0)
    mass = np.concatenate([failed[..., None, :], succeeded[..., None, :],
                           residual[..., None, :] * shares[:, None]], axis=3)
    if mass.min() < -1e-10:
        raise ValueError("Negative class mass")
    mass = mass.clip(min=0)
    np.testing.assert_allclose(mass[:, :, :, 2:].sum(axis=3), residual, atol=1e-11)
    np.testing.assert_allclose(mass[:, :, :, :2].sum(axis=-1),
                               np.repeat(confirmed[:, :, :3, None], 2, axis=3), atol=1e-11)
    cdf = np.concatenate([cdf, mass[:, :, :, 2].cumsum(-1), mass[:, :, :, 3].cumsum(-1)], axis=2)
    slope = np.concatenate([slope, mass.reshape(4, 261, 18, 125)], axis=2)
    return cdf, slope, confirmed, rate


class Holds(JointMatches):
    def rates(self, out, methods, history, q):
        result = super().rates(out, methods, history, q)
        out.config["research"].update(reference=methods[0], change="Lone first hold and pickoff audit")
        a = pd.read_parquet(out.source(completed(ROOT, "opportunity") / "opportunities.parquet"))
        records = pd.read_parquet(out.source(completed(ROOT, "RunnerOutcomes") / "outcomes.parquet"))
        plays = pd.concat([pd.read_parquet(out.source(f), columns=joint.KEYS + ["actions", "actors"])
                           for f in sorted((REPLAY / "plays").glob("*.parquet"))])
        self.tags = classify(a, records, plays)
        reg = self.tags[self.tags.period.lt(2)]
        self.out.write("hold_labels", reg.groupby(["year", "category", "label", "pickoff"],
                       dropna=False).size().rename("n").reset_index())
        self.frequencies = []
        self.effects = []
        return result

    def prepare(self, year):
        super().prepare(year)
        self.cached = None
        past = self.tags[(self.tags.year < year) & (self.tags.period < 2)]
        if set(past.game_id).intersection(self.order[year]):
            raise ValueError("Training overlap")
        self.models_by_class = {}
        for category, fields in [(2, ["batter"]), (3, ["pitcher", "runner"])]:
            # Adjust for outs and slot. Only the identity deviations enter the kernel.
            data = past[past.category.isin([0, 1, category])].copy()
            data["outcome"] = data.category.eq(category).astype(int)
            model = joint.fit(data, fields=fields)
            self.models_by_class[category] = model
            for field in fields:
                self.effects.append(dict(year=year, field=field, n=len(data), events=data.outcome.sum(),
                                         sd=model["coef"][field].std(), gradient=model["gradient"]))
        self.out.write("effects", self.effects)

    def simulation_inputs(self, year, args):
        if self.cached is None:
            self.cached = split_mass(self.tags[self.tags.year < year], args[-2])
        self.q = args[-1][..., :3]
        return (*args[:-2], self.cached, args[-1])

    def matchup_table(self, name):
        base = super().matchup_table("TrackRun2" if name == "TrackRun2" else "Runner1")
        result = np.zeros((*base.shape[:-1], 39))
        result[..., :13] = base
        stage = MODELS.index(name)
        if stage >= 2:
            bat = values(self.models_by_class[2], "batter", self.ids)
            result[:, :, 0, :, 13:26] = np.expm1(bat[..., None])
        if stage >= 3:
            model = self.models_by_class[3]
            shift = values(model, "pitcher", self.pitchers)[:, :, None, None]
            if stage >= 4:
                runner = np.pad(values(model, "runner", self.ids), ((0, 0), (0, 0), (0, 1)))
                shift = shift + runner[:, :, None, :]
            result[:, :, 0, :, 26:] = np.expm1(shift)
        return result

    def record_slots(self, year, name, slots):
        super().record_slots(year, name, slots)
        sim = slots[..., 133:].reshape(-1, 10)
        np.testing.assert_allclose(sim[:, :6].sum(1), sim[:, 6], atol=1e-9)
        np.testing.assert_allclose(sim[:, 6].sum(), slots[..., 116].sum(), atol=1e-8)
        keys = ["game_id", "home", "slot", "outs"]
        idx = pd.MultiIndex.from_product([self.order[year], [True, False], range(1,13), range(3)],
                                         names=keys)
        d = self.tags[(self.tags.year == year) & (self.tags.period < 2)]
        obs = pd.get_dummies(d.category).reindex(columns=range(6), fill_value=0)
        obs.columns = CLASSES
        obs = pd.concat([d[keys], obs, d[["higher"]]], axis=1).assign(starts=1)
        obs = obs.groupby(keys).sum().reindex(idx, fill_value=0)
        if obs.starts.sum() != len(d):
            raise ValueError("Unmatched starts")
        for source, frame in [("simulated", pd.DataFrame(sim, columns=COUNTERS, index=idx)),
                              ("observed", obs)]:
            frame = frame.reset_index()
            frame["strength"] = pd.cut(self.q.ravel(), [-1, .5, .65, 1],
                                       labels=["low", "mid", "high"])
            grouped = frame.groupby(["outs", "slot", "strength"], observed=True)
            self.frequencies.append(grouped[list(frame.columns[4:-1])].sum().reset_index().assign(
                year=year, model=name, source=source))
        self.out.write("frequencies", pd.concat(self.frequencies, ignore_index=True))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replicate", action="store_true", help="Repeat the hold change using archived runner controls")
    if parser.parse_args().replicate:
        for index in SEEDS:
            replicate(Holds, ["HoldBatter"], "FirstHolds", index, separate=True)
    else:
        replicate(Holds, MODELS, "FirstHolds", 0, separate=True)
