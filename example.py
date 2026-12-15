"""Synthetic workflow. No measurement is taken from an inspection dataset."""
from random import Random

from cta_rank import CONDITIONS, plan, screen, select, evaluate


def example():
    rng = Random(42)

    def scores():
        return {c: rng.uniform(20, 80) for c in CONDITIONS}

    reference = scores()
    jobs = plan(reference)
    gains = {}
    for pair in jobs["pairs"]:
        probe = scores()
        gains[pair] = {c: probe[c] - reference[c] for c in CONDITIONS}
    shortlist = list(screen(reference, gains))[:3]
    development = {key: scores() for key in shortlist}
    chosen = select(development)
    print("Synthetic shortlist", shortlist)
    print("Mean selection", chosen)
    print("Rank selection", select(development, "rank"))

    # Retrospective analysis starts only after fixing the decision.
    holdout = {key: rng.uniform(20, 80) for key in jobs["triplets"]}
    print("Synthetic evaluation within the restricted pool",
          evaluate(shortlist, chosen, holdout))


if __name__ == "__main__":
    example()
