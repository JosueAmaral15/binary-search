"""Política A, lexicográfica, para o adaptador WCS-A/TSP.

Critério de decisão entre sondagens: circuito válido > custo físico menor >
expansões menores > estados gerados menores > preferência de máscara.

A escolha com menor esforço considera uma sondagem, NÃO o custo de treinar o
WCS ao longo de muitas sondagens. Esse custo é medido separadamente.
"""
from __future__ import annotations
from math import isfinite
from typing import Sequence


def objective_key(result, mask: Sequence[int], *, tie_break: str = 'prefer_zero',
                  policy: str = 'cost_then_effort') -> tuple:
    if policy not in ('strict_cost', 'cost_then_effort'):
        raise ValueError('Política de avaliação inválida')
    if tie_break not in ('prefer_zero', 'prefer_active'):
        raise ValueError('Política de máscara inválida')
    mask_pref = len(mask) if tie_break == 'prefer_zero' else -len(mask)
    if result.route is not None:
        if not isfinite(result.physical_cost):
            raise ValueError('Rota com custo inválido')
        if policy == 'strict_cost':
            return (0, result.physical_cost, mask_pref, result.expanded, result.generated)
        return (0, result.physical_cost, result.expanded, result.generated, mask_pref)
    # Falha sob orçamento NÃO prova inexistência de circuito.
    if policy == 'strict_cost':
        return (1, -result.deepest, mask_pref, result.expanded, result.generated)
    return (1, -result.deepest, result.expanded, result.generated, mask_pref)


def is_improvement(candidate, incumbent, *, tolerance: float = 1e-9,
                   policy: str = 'cost_then_effort') -> bool:
    """Nunca aceita rota mais cara; empate admite menor esforço por sondagem.

    Não usa oracle nem custo ótimo conhecido. Comparações lexicográficas são
    deliberadamente estritas: mesma rota e mesmo esforço não são melhoria.
    """
    if policy not in ('strict_cost','cost_then_effort'):
        raise ValueError('Política inválida')
    if candidate.route is not None and incumbent.route is None:
        return True
    if candidate.route is None and incumbent.route is not None:
        return False
    if candidate.route is None:
        if candidate.deepest > incumbent.deepest:
            return True
        if candidate.deepest < incumbent.deepest:
            return False
        return policy == 'cost_then_effort' and (
            candidate.expanded, candidate.generated
        ) < (incumbent.expanded, incumbent.generated)
    if candidate.physical_cost < incumbent.physical_cost - tolerance:
        return True
    if candidate.physical_cost > incumbent.physical_cost + tolerance:
        return False
    return policy == 'cost_then_effort' and (
        candidate.expanded, candidate.generated
    ) < (incumbent.expanded, incumbent.generated)
