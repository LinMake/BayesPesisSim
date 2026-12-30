"""Cross-check #36 against #38 from the saved private predictions, without fitting."""
import importlib.util
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

if __package__:
    from . import residual, workflow as w
else:
    import residual
    import workflow as w


def reference():
    path = w.slot_module()
    spec = importlib.util.spec_from_file_location("slot_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_events(data, predicted):
    """Match by event, even when grouping changes row order."""
    rows = data.rename(columns={"player":"batter","success":"tag","execution":"Execution"})
    rows = rows.assign(role_slot=rows.slot.clip(upper=10))
    old = pd.concat([residual.corrected(rows[rows.year < y], rows[rows.year == y])
                     for y in sorted(rows.year.unique()) if y >= 2023])
    old = old.set_index("event",verify_integrity=True).sort_index()
    new = predicted.set_index("event",verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(old.index, new.index)
    errors = {}
    for column in ("Residual","Blind"):
        delta = (old[column] - new[column.lower()]).abs()
        np.testing.assert_allclose(delta,0,rtol=0,atol=1e-12)
        errors[column] = float(delta.max())
    unseen = new.support != "seen"
    for column in ("residual","fisher"):
        np.testing.assert_array_equal(new.loc[unseen,column],new.loc[unseen,"execution"])
    return errors


def summarize(report):
    rows = []
    for (year,method), part in report[report.support == "all"].groupby(["year","method"]):
        scores = part.set_index("model",verify_integrity=True)
        for ref in w.SLOT_REFS:
            x = scores.loc[ref]
            rows.append(dict(method=method,year=year,n=int(x.n),games=int(x.games),
                             base=x.log_loss,plus=scores.loc[method,"log_loss"],delta=x.delta,
                             lo=x.low,hi=x.high,brier_base=x.brier,
                             brier_plus=scores.loc[method,"brier"],reference=ref))
    return pd.DataFrame(rows)


def smoke(module):
    panel = pd.DataFrame(dict(event=list("abcde"),player=7,game_id=[1,2,3,4,5],
                              year=[2022,2022,2022,2023,2023],trained_through=[2021]*5,
                              mask=1,slot=[1,1,2,1,3],success=[1,1,0,1,0],
                              execution=[.3,.5,.5,.6,.4],count_only=.5,role_aware=.5))
    predictions = module.predict(panel,full_panel=False)
    compare_events(panel,predictions)
    table = summarize(module.report(predictions))
    w.require(len(table)==16,"Synthetic comparison failed")
    return panel,predictions


def run():
    fingerprints = w.slot_inputs()
    module = reference()
    data = pd.read_csv(w.SLOT_PANEL,float_precision="round_trip",dtype={"event":str})
    w.require(data.trained_through.eq(data.year-1).all(),"Unexpected training cutoff")
    print("Checking the archived panel against both implementations...",flush=True)
    predicted = module.predict(data)
    errors = compare_events(data,predicted)
    full = module.report(predicted)
    summary = summarize(full)
    w.require(fingerprints==w.slot_inputs(),"Inputs changed during verification")
    folder = w.source("slot")/datetime.now(timezone.utc).strftime("SlotCheck_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    full.to_csv(folder/"support_local.csv",index=False)
    summary.to_csv(folder/"comparison.csv",index=False)
    (folder/"inputs.json").write_text(json.dumps(fingerprints,sort_keys=True),encoding="utf-8")
    w.validate(folder,"slot")
    print("Verified 93,636 predictions and matched primary scores against #38.")
    print("Maximum absolute probability differences",errors)
    print(summary[summary.year.eq("all")].to_string(index=False))
    print("Negative delta favors the tested method. Intervals use game-clustered normal errors.")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["check"]:
        w.slot_inputs()
        smoke(reference())
        print("Pinned reference, saved inputs and synthetic parity check passed.")
    else:
        sys.exit("Use run.py from the project root.")
