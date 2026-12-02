"""Fund buys from cash and the sells that will actually execute.

Band filtering is applied per order, so it can drop small sells while keeping
the buy they were meant to fund (e.g. 34/34/32 -> 33.1/33.1/33.8 under a 1%
band keeps a 1.8% buy and drops both 0.9% sells). Orders sent to a person, or
booked on their behalf, must be fundable: buys are scaled to cash plus the
proceeds of sells that execute — a PDT-blocked sell funds nothing.
"""

from __future__ import annotations


def fund_buys(trades: list[dict], cash: float, min_trade_dollars: float = 0.0
              ) -> tuple[list[dict], dict]:
    """(orders, funding): sells unchanged, buys scaled to the budget.

    trades: dicts with side, dollars (signed: buys > 0, sells < 0), price and
    optionally pdt.allowed. Buys that shrink below ``min_trade_dollars`` are
    dropped. funding reports cash, sell proceeds, requested buys and the
    scale applied (1.0 = fully funded).
    """
    sells = [t for t in trades if t["side"] == "sell"]
    buys = [t for t in trades if t["side"] == "buy"]
    proceeds = sum(abs(t["dollars"]) for t in sells
                   if (t.get("pdt") or {}).get("allowed", True))
    budget = max(float(cash), 0.0) + proceeds
    need = sum(float(t["dollars"]) for t in buys)
    scale = 1.0 if need <= budget + 0.005 else max(budget, 0.0) / need
    orders = list(sells)
    for t in buys:
        dollars = float(t["dollars"]) * scale
        if dollars + 1e-9 < max(min_trade_dollars, 0.01):
            continue
        price = t.get("price")
        quantity = dollars / price if price else t.get("quantity", 0.0) * scale
        orders.append({**t, "dollars": round(dollars, 2), "quantity": round(quantity, 6)})
    return orders, {"cash": round(float(cash), 2), "sell_proceeds": round(proceeds, 2),
                    "buys_requested": round(need, 2), "scale": round(scale, 6)}
