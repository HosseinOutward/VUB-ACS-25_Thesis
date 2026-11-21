"""What-if: bound blown two-bin stages by sending them uncoded (1 bit/float), via an encoder flag or a lag-one server rule."""

import numpy as np
import pandas as pd

from Experiments.SvT.decompose import load, prepare, square


def capped(rows: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Replace stage increments (acquisition excluded) by 1 bit where `rule` switches the stage to uncoded."""
    inc = np.stack(rows.inc).copy()
    coded = inc - np.c_[rows.acq.to_numpy(), np.zeros((len(rows), inc.shape[1] - 1))]
    if rule == "flag":  # encoder knows its oracle prior rate; one flag bit per stage per vector is negligible
        coded = np.minimum(coded, 1.0)
    else:  # server switches a stage to uncoded if it cost >1 bit for this client in the previous round
        prev = pd.DataFrame(list(coded), index=rows.index).groupby([rows.seed, rows.client_id]).shift(1).to_numpy()
        coded = np.where(np.nan_to_num(prev) > 1.0, 1.0, coded)
    return rows.assign(inc=list(coded + np.c_[rows.acq.to_numpy(), np.zeros((len(rows), inc.shape[1] - 1))]))


def main() -> None:
    data = {n: prepare(r) for n, r in load().items() if n != "SOR"}
    mask = np.ones(len(data["O"]), bool)
    square(data, mask, "Baseline")
    for rule in ("flag", "lag1"):
        square({n: capped(r, rule) for n, r in data.items()}, mask, f"Blown stages sent uncoded, rule={rule}")


if __name__ == "__main__":
    main()
