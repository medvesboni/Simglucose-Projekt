from simglucose.simulation.env import risk_diff


def tir_reward(bg_last_hour):
    """+1 tartományban, -1 magas, -5 hipo (a hipót erősebben bünteti)."""
    bg = bg_last_hour[-1]
    if bg < 70:
        return -5.0
    if bg > 180:
        return -1.0
    return 1.0


REWARDS = {
    "risk_diff": risk_diff,  # a simglucose alapértelmezése
    "tir": tir_reward,
}
