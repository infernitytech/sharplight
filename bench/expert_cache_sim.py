#!/usr/bin/env python3
"""Replays an expert-cache access trace (SHARPLIGHT_EXPERT_TRACE) against cache policies.

The trace has one line per pass that holds experts: "A <group> <weight> <experts>". Consecutive lines of one group are one
access of that layer (the CPU's and the GPU's shares of a split pass, gate / up and down). The unit is one expert of one
layer (all its weights); every unit has the same size, so the cache is a count of units. Experts of the access in progress
cannot be evicted (the pass holds them), as in ExpertSlotPool.

    python bench/expert_cache_sim.py trace.tsv [--fractions 0.05,0.08,0.15,0.26] [--skip-prefill N]
"""
import argparse
import collections
import sys


def read_trace(path):
    accesses = []
    group, current = None, set()
    experts_per_group = collections.defaultdict(int)
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4 or parts[0] != "A":
            continue
        g = parts[1]
        ids = [int(x) for x in parts[3].split(",") if x]
        if g != group and group is not None:
            accesses.append((group, sorted(current)))
            current = set()
        group = g
        current.update(ids)
        experts_per_group[g] = max(experts_per_group[g], max(ids) + 1 if ids else 0)
    if group is not None:
        accesses.append((group, sorted(current)))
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
    args = ap.parse_args()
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


if __name__ == "__main__":
    main()
