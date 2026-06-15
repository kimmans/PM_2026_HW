"""Evaluation: footprints similarity (Berti et al. eq. D2), activity coverage, replay F-score."""
import pm4py
from pm4py.algo.discovery.footprints import algorithm as fp_discovery


def powl_footprints(powl_root):
    """POWL -> Petri net -> footprints. Returns (seq:set, par:set, activities:set)."""
    net, im, fm = pm4py.convert_to_petri_net(powl_root)
    fp = fp_discovery.apply(net, im, fm)
    return set(fp.get("sequence", set())), set(fp.get("parallel", set())), set(fp.get("activities", set()))


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def footprints_similarity(powl_gen, powl_ref):
    """Berti et al. (D2): |Seq∩Seq'|+|Par∩Par'| / |Seq∪Seq'|+|Par∪Par'|."""
    sg, pg, ag = powl_footprints(powl_gen)
    sr, pr, ar = powl_footprints(powl_ref)
    denom = len(sg | sr) + len(pg | pr)
    sim = (len(sg & sr) + len(pg & pr)) / denom if denom else 1.0
    return sim, jaccard(ag, ar)


def replay_fscore(powl_gen, powl_ref, n_traces=200):
    """Playout reference -> token replay fitness on generated net; and reverse for precision proxy."""
    log = pm4py.play_out(*pm4py.convert_to_petri_net(powl_ref))
    net, im, fm = pm4py.convert_to_petri_net(powl_gen)
    fitness = pm4py.fitness_token_based_replay(log, net, im, fm)["average_trace_fitness"]
    precision = pm4py.precision_token_based_replay(log, net, im, fm)
    f = 2 * fitness * precision / (fitness + precision) if (fitness + precision) else 0.0
    return fitness, precision, f
