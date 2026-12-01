"""Freeze predictions using the paper's archived fits, prior to receiving any new results."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def predict():
    src = json.loads((HERE / "archived-cost-model.json").read_text())
    p = src["paths"]
    large = src["large"]
    small = p["D_MRG16_Q8_G2_K64_W"]
    pull = p["PULLW_SLT"]

    def t(path, m, n):
        return path["fixed_us"] * 1000 + 8*m*(path["per_row_ns"] + n*path["per_row_col_ns"])

    def direction(r):
        if r > 1.10:
            return "in_place"
        return "pull" if r < 1 / 1.10 else "no_direction"

    rows, crossovers = [], {}
    for n in [1024, 1536, 2048, 2816, 3072]:
        row_delta = small["per_row_ns"] - pull["per_row_ns"] + n*(small["per_row_col_ns"] - pull["per_row_col_ns"])
        crossovers[n] = 1000*(pull["fixed_us"] - small["fixed_us"])/(8*row_delta)
        for m in [8, 64, 1024, 4096]:
            r_small = t(pull, m, n) / t(small, m, n)
            # The paper fits the large-configuration slope and pull intercept/column cost
            # to the three prefills, and uses the small and grid pull fixed costs respectively.
            pull_ns = 1000*pull["fixed_us"] + 8*m*(large["pull_per_row_ns"] + n*large["pull_per_row_col_ns"])
            large_ns = 1000*small["fixed_us"] + 8*m*n*large["in_place_per_row_col_ns"]
            ratio = pull_ns / large_ns
            rows.append(dict(n=n,m=m,small_pull_over_direct=r_small,small_direction=direction(r_small),
                             large_pull_over_direct=ratio,large_direction=("no_direction" if n == 2048 else direction(ratio))))
    return dict(ratio="predicted pull time / predicted in-place time",
                large_model="transfer of prefill fit to grid; not independently trained on large-grid measurements",
                small_crossover_M=crossovers, predictions=rows,
                mechanism_A="With local input the large kernel retains the per-column disadvantage; pull incurs a width-independent cost per row.",
                mechanism_B="With local input, the matched consumer becomes faster than with peer input, and this gap increases with column tiles.",
                near_tie="Ratios in [1/1.10, 1.10] have no direction. The plan additionally withholds a direction for large at N=2048. Neither explanation must win.")


if __name__ == "__main__":
    print(json.dumps(predict(), indent=2))
