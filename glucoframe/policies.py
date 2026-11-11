"""Referencia-szabályzók a kiértékelőhöz. Mindegyik a session control módjához igazodik."""

BOLUS_TARGET_MGDL = 140      # a simglucose BBController korrekciós célértéke
CORRECTION_ABOVE_MGDL = 150  # e fölött korrigál


def meal_bolus(obs):
    """Standard étkezési bólus (U), a simglucose BBController képlete:

    étkezés közben  szénhidrát / CR  +  (CGM > 150 esetén) (CGM - 140) / CF
    """
    if obs["cho"] <= 0:
        return 0.0
    cgm = obs["cgm_history"][-1]
    return float(obs["cho"] / obs["carb_ratio"]
                 + (cgm > CORRECTION_ABOVE_MGDL) * (cgm - BOLUS_TARGET_MGDL) / obs["correction_factor"])


def steady(obs):
    """Basal-bolus baseline: a standard terápia abban, amit a megoldás szabályoz.

    control="bolus": standard étkezési bólus (a nyugalmi bázist a keret adja).
    control="basal": nyugalmi bázis (az étkezési bólust a keret adja).
    A két mód ugyanazt a terápiát adja, ezért ugyanazt az eredményt.
    """
    if obs["control"] == "bolus":
        return meal_bolus(obs)
    return obs["basal_ss"]


def zero(obs):
    """Józanész-ellenőrzés: a szabályozott inzulinból semmi (bólus vagy bázis)."""
    return 0.0
