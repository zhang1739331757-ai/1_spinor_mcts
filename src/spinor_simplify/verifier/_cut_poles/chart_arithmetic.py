"""Denominator-aligned exact FLINT accumulation for coefficient charts."""
from collections import defaultdict
from fractions import Fraction

from spinor_mcts.evaluation.loop_minor_factored import Factored, power_term_bound


class DenominatorGrouped(Factored):
    """Cancel exact like-denominator groups before trying to clear unlike poles."""

    @classmethod
    def _bulk_sum(cls, items, *, priority=()):
        """Clear the common factored denominator and factor the numerator only once."""
        from math import lcm
        if not items:
            return cls(0)
        if len(items) == 1:
            return items[0]
        tally = defaultdict(list)
        for value in items:
            for key, exponent in value.powers.items():
                tally[key].append(exponent)
        common = {key: min(exponents) if len(exponents) == len(items) else min(0, *exponents)
                  for key, exponents in tally.items()}
        common = {k: e for k, e in common.items() if e}
        denominator = lcm(*(v.scalar.denominator for v in items))
        # Reuse common prefix products and merge partial polynomial sums on
        # a binary frontier. Repeated additions to one growing accumulator
        # would traverse the largest polynomial once per source summand.
        from collections import OrderedDict

        products = OrderedDict()
        powers = {}
        cache_terms = 0

        def bounded(polynomial):
            if hasattr(cls, "bounded"):
                return cls.bounded(polynomial)
            if len(polynomial) > cls.maximum_terms:
                raise RuntimeError("factored polynomial capacity: bulk numerator")
            return polynomial

        def expand(residual):
            nonlocal cache_terms
            if not residual:
                return cls.context.constant(1)
            key = tuple(sorted(residual, key=lambda item: (len(cls.factors[item[0]]), item)))
            for length in range(len(key), 0, -1):
                prefix = key[:length]
                if prefix in products:
                    product = products[prefix]
                    products.move_to_end(prefix)
                    break
            else:
                product = cls.context.constant(1)
                length = 0
            for i, (factor, exponent) in enumerate(key[length:], length + 1):
                identity = factor, exponent
                power = powers.get(identity)
                if power is None:
                    power = bounded(cls.factors[factor] ** exponent)
                    if len(power) <= 128 and len(powers) < 1024:
                        powers[identity] = power
                product = bounded(product * power)
                if len(product) <= 4096:
                    while products and cache_terms + len(product) > 160000:
                        _, dropped = products.popitem(last=False)
                        cache_terms -= len(dropped)
                    products[key[:i]] = product
                    cache_terms += len(product)
            return product

        terms = [
            (value.scalar.numerator * (denominator // value.scalar.denominator),
             {k: value.powers.get(k, 0) - common.get(k, 0)
              for k in value.powers.keys() | common.keys()
              if value.powers.get(k, 0) != common.get(k, 0)})
            for value in items
        ]

        def evaluate(group, depth):
            if len(group) >= 12 and depth < 24:
                counts = defaultdict(int)
                for _, powers in group:
                    for key in powers:
                        counts[key] += 1
                eligible = [k for k, count in counts.items() if count >= 4 and len(cls.factors[k]) > 1]
                if eligible:
                    key = max(eligible, key=lambda k: ((counts[k] - 1) * len(cls.factors[k]), k))
                    divisible = []
                    rest = []
                    for coefficient, powers in group:
                        if key in powers:
                            residual = dict(powers)
                            residual[key] -= 1
                            if not residual[key]:
                                del residual[key]
                            divisible.append((coefficient, residual))
                        else:
                            rest.append((coefficient, powers))
                    left = evaluate(divisible, depth + 1)
                    right = evaluate(rest, depth + 1)
                    return bounded(left * cls.factors[key] + right) if left else right

            partials = []
            for coefficient, powers in group:
                polynomial = expand(tuple(powers.items())) * coefficient
                level = 0
                while level < len(partials) and partials[level] is not None:
                    polynomial = bounded(polynomial + partials[level])
                    partials[level] = None
                    level += 1
                if level == len(partials):
                    partials.append(polynomial)
                else:
                    partials[level] = polynomial
            summed = cls.context.constant(0)
            for partial in partials:
                if partial is not None:
                    summed = bounded(summed + partial)
            return summed

        summed = evaluate(terms, 0)

        return cls.finish_sum(summed, denominator, common, priority)

    @classmethod
    def finish_sum(cls, summed, denominator, common, priority=()):
        return (cls(summed) * cls.build(Fraction(1, denominator), common)).cross_cancel()

    @classmethod
    def sum_many(cls, values):
        by_denominator = defaultdict(list)
        for value in values:
            if value.scalar:
                signature = tuple(sorted((k, e) for k, e in value.powers.items() if e < 0))
                by_denominator[signature].append(value)
        merged = []
        for items in by_denominator.values():
            if len(items) < 5:
                merged.extend(items)
                continue
            try:
                total = cls._bulk_sum(items)
            except RuntimeError as exc:
                if not str(exc).startswith("factored polynomial capacity:"):
                    raise
                merged.extend(items)
            else:
                if total.scalar:
                    merged.append(total)
        if 2 <= len(merged) <= 96 and cls.context is not None:
            try:
                return cls._bulk_sum(merged)
            except RuntimeError as exc:
                if not str(exc).startswith("factored polynomial capacity:"):
                    raise
        return super().sum_many(merged)

    def addition_within_capacity(self, other):
        if super().addition_within_capacity(other):
            return True
        other = self.coerce(other)
        keys = self.powers.keys() | other.powers.keys()
        common = {k: min(self.powers.get(k, 0), other.powers.get(k, 0)) for k in keys}
        cls = type(self)

        def support(value):
            degrees = [0] * int(cls.context.nvars())
            count = 1
            for key, shared in common.items():
                exponent = value.powers.get(key, 0) - shared
                if exponent:
                    factor = cls.factors[key]
                    count *= power_term_bound(len(factor), exponent, cls.maximum_terms)
                    for i, degree in enumerate(factor.degrees()):
                        degrees[i] += exponent * int(degree)
            box = 1
            for degree in degrees:
                box *= degree + 1
            return min(count, box)

        return support(self) + support(other) <= cls.maximum_terms


def evaluate_frontier(data, atom_images, engine, *, summand_cap=50000, profile_inverses=False):
    """Keep unlike rational summands separate until an inverse or the root forces a merge.

    A term is an exact rational scalar times a product of FLINT polynomial
    factors. The same factor signature can cancel across distributive boundaries.
    """
    nodes = data["nodes"]
    def children(node):
        return [node["base"]] if node["type"] == "power" else node.get("children", ())

    targets = set()
    required = None
    sizes = []
    if profile_inverses:
        pending = [data["root"]]
        reachable = set()
        while pending:
            index = pending.pop()
            if index not in reachable:
                reachable.add(index)
                node = nodes[index]
                if node["type"] == "power" and node["exponent"] < 0:
                    targets.add(node["base"])
                pending.extend(children(node))
        required = set()
        pending = list(targets)
        while pending:
            index = pending.pop()
            if index not in required:
                required.add(index)
                pending.extend(children(nodes[index]))
    remaining = defaultdict(int)
    for index, node in enumerate(nodes):
        if required is not None and index not in required:
            continue
        for child in ([node["base"]] if node["type"] == "power" else node.get("children", ())):
            remaining[child] += 1
    remaining[data["root"]] += 1
    values = {}
    wide_frontier = hasattr(engine, "frontier_summand_cap") and not profile_inverses
    if wide_frontier:
        summand_cap = engine.frontier_summand_cap

    def combine_signatures(terms):
        grouped = defaultdict(Fraction)
        for term in terms:
            if term.scalar:
                signature = tuple(sorted(term.powers.items()))
                grouped[signature] += term.scalar
                if wide_frontier and not grouped[signature]:
                    del grouped[signature]
            if len(grouped) > summand_cap:
                if hasattr(engine, "telemetry"):
                    engine.telemetry["peak_summands"] = max(engine.telemetry["peak_summands"], len(grouped))
                    engine.publish_progress(force=True)
                raise RuntimeError(f"factored polynomial capacity: deferred summand cap {summand_cap} "
                                   f"at node {engine.current_node}")
        if wide_frontier:
            engine.telemetry["peak_summands"] = max(engine.telemetry["peak_summands"], len(grouped))
        return [engine.build(q, dict(signature)) for signature, q in grouped.items() if q]

    def product(left, right):
        limit = engine.frontier_product_cap if wide_frontier else summand_cap * 2
        if len(left) * len(right) > limit:
            raise RuntimeError(f"factored polynomial capacity: deferred product cap {limit} "
                               f"at node {engine.current_node}")
        return combine_signatures(a * b for a in left for b in right)

    for idx, node in enumerate(nodes):
        if required is not None and idx not in required:
            continue
        engine.current_node = idx
        kind = node["type"]
        ch = children(node)
        if kind == "rational":
            val = [engine(Fraction(int(node["numerator"]), int(node["denominator"])))]
        elif kind == "bracket":
            val = [atom_images(node)]
        elif kind == "add":
            val = combine_signatures(term for j in ch for term in values[j])
        elif kind == "multiply":
            val = [engine(1)]
            for j in sorted(ch, key=lambda j: len(values[j])):
                val = product(val, values[j])
        elif kind == "power":
            exponent = node["exponent"]
            base = values[ch[0]]
            if exponent < 0:
                val = [engine.sum_many(base) ** exponent]
            elif len(base) == 1:
                val = [base[0] ** exponent]
            else:
                val = [engine(1)]
                for _ in range(exponent):
                    val = product(val, base)
        else:
            raise ValueError("chart frontier requires a parameter-free expression")
        if profile_inverses and idx in targets:
            base = engine.sum_many(val)
            if not base.scalar:
                raise ZeroDivisionError(f"identically zero inverse base at node {idx}")
            sizes.append(base.numerator_terms() if hasattr(base, "numerator_terms") else len(base.n))
            val = [base]
        values[idx] = val
        for child in ch:
            remaining[child] -= 1
            if remaining[child] == 0:
                del values[child]
    if profile_inverses:
        return {"inverse_base_count": len(sizes), "max_lifted_inverse_base_terms": max(sizes, default=0),
                "total_lifted_inverse_base_terms": sum(sizes)}
    engine.current_node = data["root"]
    return engine.sum_many(values[data["root"]])
