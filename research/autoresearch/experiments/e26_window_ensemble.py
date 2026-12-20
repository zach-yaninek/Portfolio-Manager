"""Round 2, R4: #27 averaged over the four regime-model training windows.

The training start moves the dev Sharpe by about 0.1-0.2 (DESIGN.md 12.6),
the largest hidden degree of freedom. This runs #27 once per training
window (2003, 2005, 2008, 2010: each window's own returns and walk-forward
regime paths) and holds the equal-weight average of their targets; a window
whose models have not started yet sits out. The smart rule prices the move
with the members' average mean; the trigger is the run's own market regime.
"""

from dataclasses import replace

import pandas as pd

from research.autoresearch import blocks as B

DESCRIPTION = "#27 averaged over the four training windows (model averaging)"


def build(ctx):
    cfg = ctx.cfg
    members = [B.estimator(w, cfg) for w in B.window_contexts(ctx)]
    own = B.estimator(ctx, cfg)

    def estimates(date):
        return [e for e in (m(date) for m in members) if e is not None]

    def target(date):
        ws = []
        for e in estimates(date):
            allowed = [s for s in e.mu.index if s not in B.INVERSE]
            w = B.max_sharpe(e, cfg, ctx.hurdle, allowed=allowed)
            if w is not None:
                ws.append(w)
        if not ws:
            return None
        return B.blend(pd.concat(ws, axis=1).fillna(0.0).mean(axis=1), cfg)

    def est_fn(date):
        e, es = own(date), estimates(date)
        if e is None or not es:
            return e
        return replace(e, mu=pd.concat([x.mu for x in es], axis=1).mean(axis=1))

    return B.plan(target, ctx, cfg, est_fn)
