This repository contains an implementation of a symbolic program synthesizer that:

Learns arithmetic and algebraic expressions from input-output pairs.

Uses a library of primitive operations (add, gcd, mod, etc.) and extends it dynamically.

Scores expressions based on MDL (Minimum Description Length).

Uses adversarial probing to refine expressions and improve generalization.

Supports abstracting frequently used subexpressions into reusable lemmas.

This approach can learn mathematical functions like LCM, GCD, floor/ceil behaviors, etc., from example data alone.