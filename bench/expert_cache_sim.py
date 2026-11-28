#!/usr/bin/env python3
"""Replays an expert-cache access trace (SHARPLIGHT_EXPERT_TRACE) against cache policies.

The trace has one line per pass that holds experts: "A <group> <weight> <experts>". Consecutive lines of one group are one
access of that layer (the CPU's and the GPU's shares of a split pass, gate / up and down). The unit is one expert of one
layer (all its weights); every unit has the same size, so the cache is a count of units. Experts of the access in progress
cannot be evicted (the pass holds them), as in ExpertSlotPool.

Next-layer predictions (SHARPLIGHT_EXPERT_PREDICT, round 8) add lines "P <group> <weight> <experts>": the experts the next
routed layer <group> is predicted to select, best first. The store submits their reads behind the predicting layer's own, so
the replay applies a prediction after the next access. --predict R1,R2,... replays the frequency policy with the best R
predicted experts of each prediction read ahead (a read ahead counts a use, as in the store) and reports, per cache size,
the misses (reads a pass waits for) and all reads per access (misses + predicted reads), both in % of the accesses.

Round 9 traces a fifth column on "P" lines: each predicted expert's normalized router score (its top-k value over the row's
top-k sum, the largest over the pass's rows). An --predict entry is then also an admission by score: "m0.8" reads per
prediction the best experts until their scores reach 0.8 of the row (SHARPLIGHT_EXPERT_PREDICT_MASS), "m0.8r6" at most 6 of
them, "w0.1" every expert scored at least 0.1.

    python bench/expert_cache_sim.py trace.tsv [--fractions 0.05,0.08,0.15,0.26] [--skip-prefill N] [--predict 8,5,m0.8,w0.1]
"""
import argparse
import collections
import sys


def read_trace(path, predictions=None):
    """Accesses (group, sorted experts) in order. With a list `predictions`, appends per access the predictions
    (group, experts best first) that apply after it: those traced before its first line."""
    accesses = []
    group, current = None, set()
    pending, attached = [], []
    experts_per_group = collections.defaultdict(int)
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4 or parts[0] not in ("A", "P"):
            continue
        g = parts[1]
        ids = [int(x) for x in parts[3].split(",") if x]
        if parts[0] == "P":
            scores = [float(x) for x in parts[4].split(",")] if len(parts) > 4 and parts[4] else None
            pending.append((g, ids, scores))
            continue
        if g != group and group is not None:
            accesses.append((group, sorted(current)))
            if predictions is not None:
                predictions.append(attached)
            current, attached = set(), []
        attached.extend(pending)
        pending = []
        group = g
        current.update(ids)
        experts_per_group[g] = max(experts_per_group[g], max(ids) + 1 if ids else 0)
    if group is not None:
        accesses.append((group, sorted(current)))
        if predictions is not None:
            predictions.append(attached + pending)
    return accesses, experts_per_group


class Policy:
    def __init__(self, capacity):
        self.capacity = capacity
        self.clock = 0
        self.items = {}  # key -> state

    def access(self, keys):
        """Returns the number of hits; every key is resident afterwards (or the access exceeds the cache)."""
        held = set(keys)
        hits = 0
        for k in keys:
            self.clock += 1
            if k in self.items:
                hits += 1
                self.hit(k)
            else:
                if len(self.items) >= self.capacity:
                    victim = self.victim(held)
                    if victim is None:
                        continue
                    self.evict(victim)
                self.insert(k)
        return hits

    def evict(self, k):
        del self.items[k]


class Lru(Policy):
    def hit(self, k):
        self.items[k] = self.clock

    def insert(self, k):
        self.items[k] = self.clock

    def victim(self, held):
        best = None
        for k, t in self.items.items():
            if k not in held and (best is None or t < best[1]):
                best = (k, t)
        return best and best[0]


class Slru(Policy):
    """The round-6 pool: uses since admission; >= 2 uses protected up to 80 % of the slots."""

    def hit(self, k):
        self.items[k] = [self.clock, self.items[k][1] + 1]

    def insert(self, k):
        self.items[k] = [self.clock, 1]

    def victim(self, held):
        protected = sum(1 for v in self.items.values() if v[1] >= 2)
        overfull = protected > 0.8 * self.capacity
        best_p = best_n = best = None
        for k, (t, u) in self.items.items():
            if k in held:
                continue
            if best is None or t < best[1]:
                best = (k, t)
            if u >= 2:
                if best_p is None or t < best_p[1]:
                    best_p = (k, t)
            elif best_n is None or t < best_n[1]:
                best_n = (k, t)
        pick = best_p if overfull and best_p else best_n or best
        return pick and pick[0]


class Lfu(Policy):
    """Frequency over all accesses (kept after eviction), halved every `age` x capacity accesses; ties by recency."""

    def access_read_ahead(self, keys, unused, held):
        """An access where read-ahead units in `unused` already counted their use at the read; `held` cannot be evicted."""
        for k in keys:
            self.clock += 1
            if k in self.items:
                if k in unused:
                    self.items[k] = self.clock
                else:
                    self.hit(k)
            else:
                if len(self.items) >= self.capacity:
                    victim = self.victim(held)
                    if victim is None:
                        continue
                    self.evict(victim)
                self.insert(k)

    def prefetch(self, k, held, count=True):
        if len(self.items) >= self.capacity:
            victim = self.victim(held)
            if victim is None:
                return False
            self.evict(victim)
        self.clock += 1
        if count:
            self.insert(k)
        else:
            self.items[k] = self.clock
        return True

    def __init__(self, capacity, age=4):
        super().__init__(capacity)
        self.freq = collections.defaultdict(int)
        self.age_every = age * capacity
        self.since_age = 0

    def count(self, k):
        self.freq[k] += 1
        self.since_age += 1
        if self.since_age >= self.age_every:
            self.since_age = 0
            for key in list(self.freq):
                self.freq[key] >>= 1
                if self.freq[key] == 0:
                    del self.freq[key]

    def hit(self, k):
        self.count(k)
        self.items[k] = self.clock

    def insert(self, k):
        self.count(k)
        self.items[k] = self.clock

    def victim(self, held):
        best = None
        for k, t in self.items.items():
            if k in held:
                continue
            score = (self.freq.get(k, 0), t)
            if best is None or score < best[1]:
                best = (k, score)
        return best and best[0]


class Lrfu(Policy):
    """Exponentially decayed access count (LRFU): each access adds 1, the count halves every `half` x capacity accesses."""

    def __init__(self, capacity, half=1.0):
        super().__init__(capacity)
        self.lam = 1.0 / (half * capacity)
        self.crf = {}  # key -> log2 of the count at the clock 0 (kept after eviction)

    def bump(self, k):
        import math
        t = self.clock * self.lam
        old = self.crf.get(k)
        # log2(2^old + 2^t), stored relative to clock 0
        if old is None:
            self.crf[k] = t
        else:
            hi, lo = max(old, t), min(old, t)
            self.crf[k] = hi + math.log2(1 + 2 ** (lo - hi))

    def hit(self, k):
        self.bump(k)
        self.items[k] = self.crf[k]

    def insert(self, k):
        self.bump(k)
        self.items[k] = self.crf[k]

    def victim(self, held):
        best = None
        for k, v in self.items.items():
            if k not in held and (best is None or v < best[1]):
                best = (k, v)
        return best and best[0]


class Opt(Policy):
    """Belady: evicts the unit used again latest (needs the future)."""

    def __init__(self, capacity, future):
        super().__init__(capacity)
        self.future = future  # key -> deque of access indices
        self.step = 0

    def access(self, keys):
        for k in keys:
            self.future[k].popleft()
        hits = super().access(keys)
        self.step += 1
        return hits

    def hit(self, k):
        self.items[k] = 0

    def insert(self, k):
        self.items[k] = 0

    def victim(self, held):
        best = None
        for k in self.items:
            if k in held:
                continue
            nxt = self.future[k][0] if self.future[k] else float("inf")
            if best is None or nxt > best[1]:
                best = (k, nxt)
        return best and best[0]


def admit(ids, scores, spec):
    """The predicted experts an admission `spec` reads (see the module doc): a rank count, "m<share>[r<ranks>]" or "w<score>"."""
    if spec[0] == "w":
        if scores is None:
            sys.exit("score admission needs a trace with scores (round 9)")
        return [e for e, w in zip(ids, scores) if w >= float(spec[1:])]
    if spec[0] == "m":
        if scores is None:
            sys.exit("score admission needs a trace with scores (round 9)")
        share, _, cap = spec[1:].partition("r")
        order = sorted(zip(ids, scores), key=lambda x: -x[1])[: int(cap) if cap else None]
        out, covered = [], 0.0
        for e, w in order:
            out.append(e)
            covered += w
            if covered >= float(share):
                break
        return out
    return ids[: int(spec)]


def run_predicted(policy, accesses, predictions, ranks, skip, protect=True):
    """Frequency policy with predicted read-ahead: returns misses and reads per access unit and the share of predicted reads used.
    With `protect` a predicted unit cannot be evicted until its layer's next access, and counts a use only when that access uses
    it; without, it counts a use at the read (like other read-ahead) and is evictable at once."""
    misses = reads = total = 0
    predicted = used = 0
    unused = set()  # predicted units not used yet
    protected = collections.defaultdict(set)  # group -> predicted units held until its next access
    for i, (g, ids) in enumerate(accesses):
        keys = [(g, e) for e in ids]
        for k in keys:
            if k in unused:
                used += 1
        before = set(k for k in keys if k in policy.items)
        held = set(keys).union(*protected.values()) if protect else set(keys)
        policy.access_read_ahead(keys, set() if protect else unused, held)
        unused -= set(keys)
        protected.pop(g, None)
        m = len(keys) - len(before)
        if i >= skip:
            misses += m
            reads += m
            total += len(keys)
        for pg, pids, pscores in predictions[i]:
            for e in admit(pids, pscores, ranks):
                k = (pg, e)
                if k in policy.items:
                    continue
                hold = set(keys).union(*protected.values()) if protect else set(keys)
                if policy.prefetch(k, hold, count=not protect):
                    unused.add(k)
                    if protect:
                        protected[pg].add(k)
                    predicted += 1
                    if i >= skip:
                        reads += 1
        unused &= set(policy.items)
    return misses / max(total, 1), reads / max(total, 1), used / max(predicted, 1)


def run(policy, accesses, skip):
    hits = total = 0
    for i, (g, ids) in enumerate(accesses):
        keys = [(g, e) for e in ids]
        h = policy.access(keys)
        if i >= skip:
            hits += h
            total += len(keys)
    return hits / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--fractions", default="0.05,0.08,0.15,0.26,0.4")
    ap.add_argument("--skip-prefill", type=int, default=-1, help="accesses to leave out of the hit rate (default: one per layer, the prefill)")
    ap.add_argument("--policies", default="lru,slru,lfu,opt")
    ap.add_argument("--predict", default="", help="replay the frequency policy with predicted experts read ahead, for each admission: "
                    "R (the best R), m<share>[r<R>] (scores up to a share of the row), w<score> (scores at least)")
    ap.add_argument("--protected-only", action="store_true", help="leave out the unprotected variants")
    args = ap.parse_args()
    if args.predict:
        return main_predict(args)
    accesses, groups = read_trace(args.trace)
    units = sum(groups.values())
    skip = len(groups) if args.skip_prefill < 0 else args.skip_prefill
    print(f"{len(accesses)} layer accesses, {len(groups)} layers, {units} experts; hit rate over accesses {skip}..")
    names = args.policies.split(",")
    print("cached | " + " | ".join(names))
    for f in [float(x) for x in args.fractions.split(",")]:
        cap = max(1, int(units * f))
        row = []
        for n in names:
            if n == "lru":
                p = Lru(cap)
            elif n == "slru":
                p = Slru(cap)
            elif n.startswith("lrfu"):
                p = Lrfu(cap, float(n[4:] or 1))
            elif n.startswith("lfu"):
                p = Lfu(cap, int(n[3:] or 4))
            elif n == "opt":
                future = collections.defaultdict(collections.deque)
                for i, (g, ids) in enumerate(accesses):
                    for e in ids:
                        future[(g, e)].append(i)
                p = Opt(cap, future)
            else:
                sys.exit(f"unknown policy {n}")
            row.append(f"{100 * run(p, accesses, skip):.1f} %")
        print(f"{100 * f:.0f} % | " + " | ".join(row), flush=True)


def main_predict(args):
    predictions = []
    accesses, groups = read_trace(args.trace, predictions)
    units = sum(groups.values())
    skip = len(groups) if args.skip_prefill < 0 else args.skip_prefill
    made = sum(len(p) for p in predictions[skip:])
    hit = tot = 0
    for i in range(skip, len(accesses) - 1):
        for pg, pids, _ in predictions[i]:
            # the access of the predicted layer: the next access of group pg
            for j in range(i + 1, min(i + 4, len(accesses))):
                if accesses[j][0] == pg:
                    actual = set(accesses[j][1])
                    hit += sum(1 for e in pids if e in actual)
                    tot += len(pids)
                    break
    print(f"{len(accesses)} layer accesses, {len(groups)} layers, {units} experts; {made} predictions, "
          f"{100 * hit / max(tot, 1):.1f} % of the predicted experts selected; rates over accesses {skip}..")
    ranks = args.predict.split(",")
    protects = (True,) if args.protected_only else (False, True)
    print("cached | frequency misses | " + " | ".join(f"best {r}{' unprotected' if not protect else ''}: misses / reads / used"
                                                      for r in ranks for protect in protects) + " | Belady misses")
    for f in [float(x) for x in args.fractions.split(",")]:
        cap = max(1, int(units * f))
        base = 1 - run(Lfu(cap), accesses, skip)
        row = [f"{100 * base:.1f} %"]
        for r in ranks:
            for protect in protects:
                m, rd, u = run_predicted(Lfu(cap), accesses, predictions, r, skip, protect)
                row.append(f"{100 * m:.1f} / {100 * rd:.1f} / {100 * u:.0f} %")
        future = collections.defaultdict(collections.deque)
        for i, (g, ids) in enumerate(accesses):
            for e in ids:
                future[(g, e)].append(i)
        row.append(f"{100 * (1 - run(Opt(cap, future), accesses, skip)):.1f} %")
        print(f"{100 * f:.0f} % | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
