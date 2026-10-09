"""Referencia-szabályzók a kiértékelőhöz."""


def steady(obs):
    """Basal-bolus baseline: nyugalmi bázis (a bolust a keret adja)."""
    return obs["basal_ss"]


def zero(obs):
    """Józanész-ellenőrzés: nincs bázisinzulin."""
    return 0.0
