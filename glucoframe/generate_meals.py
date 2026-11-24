import numpy as np
from scipy.stats import truncnorm


def generate_meals(body_weight, rng=None):
    """
    Egy napra generál étkezéseket tört órákban, standard float kimenettel.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Étkezés megjelenési valószínűsége (százalékban)
    p = np.array([0.95, 0.3, 0.95, 0.3, 0.95, 0.3]) * 100

    # Időhatárok órában
    up = np.array([9.0, 10.0, 14.0, 16.0, 20.0, 23.0])
    lo = np.array([5.0, 9.0, 10.0, 14.0, 16.0, 20.0])

    # Étkezési idő: átlag és szórás órában
    mu_t = np.array([7.0, 9.5, 12.0, 15.0, 18.0, 21.5])
    sigma_t = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 0.5])

    # Étkezés mennyisége: átlag és szórás
    mu_a = np.array([0.7, 0.15, 1.1, 0.15, 1.25, 0.15]) * body_weight
    sigma_a = mu_a * 0.15

    meals = []

    for k in range(6):
        p_tmp = rng.uniform(0, 100)

        if p_tmp <= p[k]:
            # Étkezés mennyisége
            e_k = round(max(0, rng.normal(mu_a[k], sigma_a[k])))

            # Étkezési idő konvertálása tiszta Python float-tá
            a = (lo[k] - mu_t[k]) / sigma_t[k]
            b = (up[k] - mu_t[k]) / sigma_t[k]
            zeta_k = float(
                round(
                    truncnorm.rvs(a, b, loc=mu_t[k], scale=sigma_t[k], random_state=rng), 2
                )
            )

            meals.append((zeta_k, e_k))

    return meals


def generate_meals_multiple_days(body_weight, n_days, rng=None):
    """
    Több napos szimulációhoz: tiszta float időértékekkel.
    """
    if rng is None:
        rng = np.random.default_rng()

    all_meals = []
    for day in range(n_days):
        day_meals = generate_meals(body_weight, rng)
        offset = day * 24.0  # egy nap = 24 óra
        all_meals.extend((float(round(t + offset, 2)), amount) for t, amount in day_meals)

    return all_meals


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    bw = 70.8976875  # testsúly kg-ban

    meals = generate_meals(bw, rng)
    print("Generált étkezések (tiszta float értékekkel):")
    print(meals)
    
    for t, amount in meals:
        print(f"Típus: {type(t).__name__} | Idő: {t} óra -> {amount} g")