import math

from simglucose.simulation.env import risk_diff


def tir_reward(bg_last_hour):
    """sajat TIR reward függvény, a CGM-ből számolódik, nem true BG-ből."""
    bg = bg_last_hour[-1]

    if bg < 60:
        return -5.0
    if bg < 70:
        return -3.0
    if bg < 80:
        return 0.0
    if bg <= 140:
        return 1.0
    if bg <= 180:
        return 0.0
    if bg < 250:
        return -1.0

    return -2.0

def tir_v2_reward(bg_last_hour):
    """Célérték 110 mg/dL; hipónál erősebb, hipernél enyhébb büntetés."""
    bg = float(bg_last_hour[-1])

    if bg < 70:
        r = -5.0 - 0.25 * (70 - bg)
    elif bg <= 180:
        r = 5.0 - 0.03 * abs(bg - 110)
    else:
        r = -0.05 * (bg - 180)

    return max(r, -15.0)


def bump_reward(bg_last_hour):
    """Lehel Dénes-Fazakas et al. publikált Bump reward függvénye.

    Pozitív reward csak 90 és 180 mg/dL között van.
    A maximum 135 mg/dL-nél található.
    A reward CGM-ből számolódik, nem true BG-ből.
    """
    cgm = float(bg_last_hour[-1])

    if not 90.0 < cgm < 180.0:
        return 0.0

    x = (cgm - 90.0) / 45.0 - 1.0

    return math.exp(
        -1.0 / (1.0 - x * x)
    )

def bump_hypo_pen(bg_last_hour):
    """Lehel Dénes-Fazakas et al. Bump rewardjának módosított változata.

        A publikált bump 90 és 180 mg/dL között pozitív,
        maximuma 135 mg/dL-nél található.

        A saját változatunk 70 mg/dL alatt -0.5 hypo büntetést is ad.
        A reward CGM-ből számolódik, nem true BG-ből.
        """
    cgm = float(bg_last_hour[-1])

    if cgm < 70.0:
        return -0.5

    if not 90.0 < cgm < 180.0:
        return 0.0

    x = (cgm - 90.0) / 45.0 - 1.0

    return math.exp(
        -1.0 / (1.0 - x * x)
    )


REWARDS = {
    "risk_diff": risk_diff,
    "tir": tir_reward,
    "bump": bump_reward,
    "bump_hypo_pen": bump_hypo_pen,
    "tir_v2": tir_v2_reward,
}
