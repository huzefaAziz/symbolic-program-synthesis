import itertools
import math
import random
from collections import defaultdict, Counter
from typing import Callable, Any, List, Tuple, Dict, Optional

# -------------------------
# Utilities
# -------------------------

def md5(s: str) -> int:
    import hashlib
    return int(hashlib.md5(s.encode()).hexdigest(), 16)

def set_seed(seed=0):
    random.seed(seed)

# -------------------------
# Data model
# -------------------------

Example = Tuple[Any, Any]  # (x, y)

# -------------------------
# Lemmas (primitives) and symbolic programs
# -------------------------

class Lemma:
    def __init__(self, name: str, arity: int, func: Callable):
        self.name = name
        self.arity = arity
        self.func = func

    def __repr__(self):
        return f"Lemma({self.name}/{self.arity})"

# A symbolic expression: either variable 'x[i]' or application: ('call', lemma_name, args)
# We'll store as nested tuples for immutability.
# Example: ('call', 'mul', [ ('var',0), ('var',1) ])

def expr_to_str(e) -> str:
    if e[0] == 'var':
        return f"x[{e[1]}]"
    elif e[0] == 'const':
        return str(e[1])
    elif e[0] == 'call':
        name = e[1]
        args = ", ".join(expr_to_str(a) for a in e[2])
        return f"{name}({args})"
    else:
        return f"?{e}"

def expr_size(e) -> int:
    if e[0] in ('var', 'const'):
        return 1
    elif e[0] == 'call':
        return 1 + sum(expr_size(a) for a in e[2])
    return 1

def safe_eval_expr(e, x, env: Dict[str, Lemma]):
    try:
        if e[0] == 'var':
            return x[e[1]]
        if e[0] == 'const':
            return e[1]
        if e[0] == 'call':
            lemma = env[e[1]]
            args = [safe_eval_expr(a, x, env) for a in e[2]]
            return lemma.func(*args)
    except Exception:
        # NaN/invalid ops return a special token
        return float('nan')
    return float('nan')

# -------------------------
# Primitive lemma library
# -------------------------

def make_default_primitives():
    def safe_div(a, b):
        return a / b if b != 0 else float('nan')

    def safe_mod(a, b):
        return a % b if b != 0 else float('nan')

    def gcd(a, b):
        a, b = int(abs(a)), int(abs(b))
        while b:
            a, b = b, a % b
        return a

    primitives = [
        Lemma('add', 2, lambda a, b: a + b),
        Lemma('sub', 2, lambda a, b: a - b),
        Lemma('mul', 2, lambda a, b: a * b),
        Lemma('div', 2, safe_div),
        Lemma('mod', 2, safe_mod),
        Lemma('abs', 1, lambda a: abs(a)),
        Lemma('id', 1, lambda a: a),
        Lemma('min', 2, lambda a, b: a if a < b else b),
        Lemma('max', 2, lambda a, b: a if a > b else b),
        Lemma('gcd', 2, gcd),
        Lemma('floor', 1, lambda a: math.floor(a)),
        Lemma('ceil', 1, lambda a: math.ceil(a)),
    ]
    return {l.name: l for l in primitives}

# -------------------------
# Conjecture generation (enumeration with depth limit)
# -------------------------

def enumerate_exprs(num_vars: int, library: Dict[str, Lemma], max_depth: int):
    # Depth-1: variables and small constants
    constants = [0, 1, 2, 3]
    pool_by_depth = {1: []}
    for i in range(num_vars):
        pool_by_depth[1].append(('var', i))
    for c in constants:
        pool_by_depth[1].append(('const', c))

    all_exprs = set()
    def normalize(e):
        return expr_to_str(e)

    for d in range(1, max_depth + 1):
        if d not in pool_by_depth:
            pool_by_depth[d] = []
        # Build new expressions by applying lemmas to smaller-depth args
        if d > 1:
            for name, lemma in library.items():
                # Partition depth budget among args
                def depth_compositions(total, k, min_d=1):
                    if k == 1:
                        if total >= min_d:
                            yield (total,)
                        return
                    for first in range(min_d, total - (k - 1)*min_d + 1):
                        for rest in depth_compositions(total - first, k - 1, min_d):
                            yield (first, *rest)

                for comp in depth_compositions(d - 1, lemma.arity):
                    # For each depth assignment, pick expressions
                    lists = [pool_by_depth[c] for c in comp]
                    for args in itertools.product(*lists):
                        e = ('call', name, list(args))
                        s = normalize(e)
                        if s not in all_exprs:
                            all_exprs.add(s)
                            pool_by_depth[d].append(e)
        # Deduplicate within depth
        # already ensured by set

    # Aggregate all
    result = []
    for d in range(1, max_depth + 1):
        result.extend(pool_by_depth[d])
    # Simple MDL-style ranking: by size then hash-stable tie-break
    result.sort(key=lambda e: (expr_size(e), md5(expr_to_str(e)) % 10**9))
    return result

# -------------------------
# Losses, MDL, evaluation
# -------------------------

def mse(yhats, ys):
    err = 0.0
    n = 0
    for a, b in zip(yhats, ys):
        if isinstance(a, float) and math.isnan(a):
            # large penalty for invalid
            err += 1e6
        else:
            err += (a - b) ** 2
        n += 1
    return err / max(n, 1)

def evaluate_expr(e, S: List[Example], env):
    yh = []
    ys = []
    counter = []
    for x, y in S:
        yhat = safe_eval_expr(e, x, env)
        yh.append(yhat)
        ys.append(y)
        bad = (isinstance(yhat, float) and math.isnan(yhat)) or (abs(yhat - y) > 1e-9)
        if bad:
            counter.append((x, y))
    return mse(yh, ys), counter

def dl_model(e):
    # Simple code length: number of nodes times a constant
    return expr_size(e)

def dl_residuals(err, n):
    # Approximate: residual bits ~ n * log(1 + err)
    return n * math.log1p(err)

def mdl_score(err, e, S):
    return 1.0 * dl_model(e) + 0.1 * dl_residuals(err, len(S))

# -------------------------
# Adversarial probes (toy)
# -------------------------

def adversarial_probes(e, X: List[Any], oracle: Callable[[Any], Any], k=16):
    probes = []
    for _ in range(k):
        x = random.choice(X)
        # Perturb integers by small deltas, clamp positive
        xp = list(x)
        i = random.randrange(len(xp))
        delta = random.choice([-2, -1, 1, 2])
        nv = xp[i] + delta
        xp[i] = nv
        xp = tuple(xp)
        probes.append((xp, oracle(xp)))
    return probes

# -------------------------
# Library update (mine motifs)
# -------------------------

def subexpressions(e):
    res = [e]
    if e[0] == 'call':
        for a in e[2]:
            res.extend(subexpressions(a))
    return res

def update_library(library: Dict[str, Lemma], top_exprs: List, S: List[Example]):
    # Find frequent sub-expressions to add as lemmas by abstraction if useful
    freq = Counter()
    for e in top_exprs:
        for se in subexpressions(e):
            freq[expr_to_str(se)] += 1

    # Select candidates that recur and are moderately sized
    new_lemmas = []
    for s, c in freq.most_common():
        if c < 3:
            break
        # Do not add trivial vars/consts
        if s.startswith("x[") or s.isdigit():
            continue
        # Create a placeholder lemma that just re-evaluates the same expression
        # For real use, we’d abstract parameters; here we keep it literal to show the pipeline.
        name = f"lemma_{md5(s) % 10**6}"
        expr_repr = parse_expr_from_str(s)  # minimal parser below
        def make_func(expr_repr):
            def f(*args):
                # Map args to a flat x; this is a naive embedding
                x = args
                return safe_eval_expr(expr_repr, x, library)
            return f
        # Try arity=3 cap
        arity = 3
        library[name] = Lemma(name, arity, make_func(expr_repr))
        new_lemmas.append(name)
        if len(new_lemmas) >= 2:
            break
    return library

# Very small expression parser to support update_library (limited subset)
def parse_expr_from_str(s: str):
    # This is a naive parser; supports var, const, call(name(args...))
    s = s.strip()
    if s.startswith("x["):
        idx = int(s[2:-1])
        return ('var', idx)
    if s.isdigit():
        return ('const', int(s))
    # call
    # name(args)
    name, rest = s.split("(", 1)
    args_str = rest[:-1]  # drop ')'
    # split by commas respecting nest (simple)
    args = []
    depth = 0
    cur = []
    for ch in args_str:
        if ch == ',' and depth == 0:
            args.append(''.join(cur).strip())
            cur = []
        else:
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            cur.append(ch)
    if cur:
        args.append(''.join(cur).strip())
    return ('call', name, [parse_expr_from_str(a) for a in args])

# -------------------------
# Training loop (PCL)
# -------------------------

def PCL_train(
    X: List[Any],
    Y: List[Any],
    primitives: Dict[str, Lemma],
    max_depth: int = 4,
    iterations: int = 5,
    proposals_per_iter: int = 400,
    probes_per_iter: int = 50,
    stagnation_patience: int = 2
):
    S = list(zip(X, Y))  # test suite starts with data
    library = dict(primitives)
    best = None
    best_score = float('inf')
    stagnation = 0
    history_top = []

    for it in range(iterations):
        # Generate and rank conjectures
        exprs = enumerate_exprs(num_vars=len(X[0]), library=library, max_depth=max_depth)
        exprs = exprs[:proposals_per_iter]

        scored = []
        for e in exprs:
            err, cex = evaluate_expr(e, S, library)
            score = mdl_score(err, e, S)
            scored.append((score, err, e, cex))
        scored.sort(key=lambda t: t[0])

        topk = scored[:10]
        history_top.extend([e for _, _, e, _ in topk])

        # Try to break the current best candidate more
        top_score, top_err, top_e, top_cex = topk[0]
        # Build oracle from true Y (interpolate nearest by lookup)
        table = dict(zip(X, Y))
        def oracle(x):
            return table.get(x, None) or task_oracle(x)  # fallback to known oracle if defined globally

        A = adversarial_probes(top_e, X, oracle, k=probes_per_iter)
        # Evaluate with probes
        err2, cex2 = evaluate_expr(top_e, S + A, library)
        score2 = mdl_score(err2, top_e, S + A)

        if score2 < best_score:
            best = top_e
            best_score = score2
            # Commit all failures to S
            S = dedup_examples(S + top_cex + cex2 + A)
            stagnation = 0
        else:
            stagnation += 1

        # Update library with motifs from good fits
        library = update_library(library, [e for _, _, e, _ in topk], S)

        if stagnation >= stagnation_patience:
            max_depth = min(max_depth + 1, 6)
            stagnation = 0

        print(f"[iter {it}] best_score={best_score:.4f} size={expr_size(best) if best else '-'} expr={expr_to_str(best) if best else '-'} S_size={len(S)}")

    return best, library, S

def dedup_examples(S: List[Example]):
    seen = set()
    out = []
    for x, y in S:
        if (x, y) not in seen:
            seen.add((x, y))
            out.append((x, y))
    return out

# -------------------------
# Task setup: example lcm(a,b) learning
# -------------------------

def lcm(a, b):
    a, b = int(a), int(b)
    if a == 0 or b == 0:
        return 0
    g = math.gcd(a, b)
    return a // g * b

def task_dataset(n=64, lo=1, hi=12):
    X = []
    Y = []
    seen = set()
    while len(X) < n:
        a = random.randint(lo, hi)
        b = random.randint(lo, hi)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        X.append((a, b))
        Y.append(lcm(a, b))
    return X, Y

def task_oracle(x):
    return lcm(*x)

# -------------------------
# Main
# -------------------------

if __name__ == "__main__":
    set_seed(0)
    X, Y = task_dataset(n=50, lo=1, hi=12)
    primitives = make_default_primitives()
    best, library, S = PCL_train(
        X, Y, primitives,
        max_depth=4,
        iterations=6,
        proposals_per_iter=600,
        probes_per_iter=60,
        stagnation_patience=2
    )
    print("\nBest expression:")
    print(expr_to_str(best))
    # Evaluate on fresh samples
    test_X, test_Y = task_dataset(n=20, lo=1, hi=15)
    err, _ = evaluate_expr(best, list(zip(test_X, test_Y)), library)
    print(f"Test MSE: {err:.6f}")