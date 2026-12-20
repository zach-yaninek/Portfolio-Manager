"""Round 2, sensitivity: #27 with a fixed 1.5% hurdle instead of 2.5%.

Not a candidate for adoption (program.md, batch B2): it measures how much
the validated result depends on the fixed hurdle, a constant chosen in
2026-06 as a simplification and never tuned. Everything else is #27.
"""

from research.autoresearch import blocks as B

DESCRIPTION = "sensitivity: #27 with a fixed 1.5% hurdle (not for adoption)"
HURDLE = (1 + 0.015) ** (1 / 252) - 1


def build(ctx):
    cfg = ctx.cfg
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        allowed = [s for s in e.mu.index if s not in B.INVERSE]
        w = B.max_sharpe(e, cfg, HURDLE, allowed=allowed)
        return None if w is None else B.blend(w, cfg)

    return B.plan(target, ctx, cfg, est)
