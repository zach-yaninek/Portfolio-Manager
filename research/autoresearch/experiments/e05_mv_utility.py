"""Idea 3 (DAA §4.3): mean-variance utility with partial cash.

Max-Sharpe is scale-free: it is always fully invested in the tangency
portfolio. Mean-variance utility with 1'w <= 1 adds an exposure dial: when
expected excess returns are poor relative to risk, the risky weight shrinks
toward cash. Production estimates (mixture mean in excess of the 2.5% hurdle,
regime covariance), gamma 5 (DAA's value for regime-agnostic-scale means),
max 40% a name, every asset but the cash sleeve. Production otherwise.
"""

from dataclasses import replace

from research.autoresearch import blocks as B

DESCRIPTION = "MV utility, partial cash (gamma 5, production mu/Sigma, cap 0.4)"
GAMMA = 5.0


def build(ctx):
    cfg = replace(ctx.cfg)
    est = B.estimator(ctx, cfg)

    def target(date):
        e = est(date)
        if e is None:
            return None
        syms = [s for s in e.corr.index if s != cfg.cash_symbol]
        mu = e.mu.reindex(syms) - ctx.hurdle
        risky = B.mean_variance(mu, e.sigma.loc[syms, syms], GAMMA, cfg.max_weight)
        return B.blend(B.with_cash(risky, cfg.cash_symbol), cfg)

    return B.plan(target, ctx, cfg, est)
