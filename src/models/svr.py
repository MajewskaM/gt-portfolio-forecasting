"""Model SVR (Support Vector Regression) z jądrem RBF (Radial Basis Function).
kenel jako RBF (domyslna wartosc argumentu kernel dla modelu SVR) -> w odróżnieniu od jądra liniowego (linear), które sprowadzałoby SVR
 do zależności liniowej podobnej do modelu AR, pozwala uchwycić nieliniowe
 zależności między zmianamy cen z dnia na dzien a cechami GT, a w przeciwieństwie
 do jądra wielomianowego (poly) wymaga tylko jednego dodatkowego parametru (gamma),
 co ogranicza ryzyko przeuczenia przy niewielkiej liczbie obserwacji."""

from sklearn.svm import SVR

from src.models.window_model import WindowModel


class Model(WindowModel):
    name = "SVR"
    # standaryzujemy cechy i cel
    scale = True
    # Dzienne zmiany cen to głównie szum, więc stosowana jest tutaj silniejsza regularyzacja
    grid = [
        {"window": w, "C": c, "epsilon": e}
        for w in (1, 2, 3, 5, 10)
        # po kilku przebiegach siatka zostala rozszerzona (przy min 0.01 walidacja kilka razy wybrała wlasnie ta wartosc C = 0.01)
        # skala logarytmiczna aby wpływ na model miał charakter proporcjonalny
        for c in (0.001, 0.01, 0.1, 1.0)
        for e in (0.1, 0.5)
    ]

    def make_estimator(self, params):
        return SVR(kernel="rbf", gamma="scale", **params)
