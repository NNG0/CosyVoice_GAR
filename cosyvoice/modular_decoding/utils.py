from cosyvoice.modular_decoding.types import Candidates, Priors


def get_active_pairs(candidates: Candidates, priors: Priors):
    return [
        (candidate, prior)
        for candidate, prior in zip(candidates.items, priors.items)
        if not candidate.finished
    ]

def get_finished_pairs(candidates: Candidates, priors: Priors):
    return [
        (candidate, prior)
        for candidate, prior in zip(candidates.items, priors.items)
        if candidate.finished
    ]

