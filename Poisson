import re
import numpy as np
import pandas as pd
from scipy.stats import poisson
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Utilidad: limpieza de nombres de equipos
# ──────────────────────────────────────────────────────────────────────────────

def clean_team_name(raw: str) -> str:

    name = re.split(r"\s*›", raw)[0]
    return name.strip()

# ──────────────────────────────────────────────────────────────────────────────
# Función de carga y preprocesado del CSV real
# ──────────────────────────────────────────────────────────────────────────────

def load_champions_data(
    filepath: str,
    season_from: Optional[str] = None,
    season_to:   Optional[str] = None,
    stage:       Optional[str] = None,
) -> pd.DataFrame:

    df = pd.read_csv(filepath)

    # 1. Columnas necesarias
    needed = ["home_team", "away_team", "home_goals", "away_goals", "season"]
    if "Stage" in df.columns:
        needed.append("Stage")
    df = df[needed].copy()

    # 2. Eliminar filas con goles nulos
    df.dropna(subset=["home_goals", "away_goals"], inplace=True)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # 3. Limpiar nombres de equipos
    df["HomeTeam"] = df["home_team"].apply(clean_team_name)
    df["AwayTeam"] = df["away_team"].apply(clean_team_name)
    df.rename(columns={"home_goals": "HomeGoals", "away_goals": "AwayGoals"}, inplace=True)

    # 4a. Filtro por temporada
    if season_from:
        df = df[df["season"] >= season_from]
    if season_to:
        df = df[df["season"] <= season_to]

    # 4b. Filtro por fase
    if stage and "Stage" in df.columns:
        df = df[df["Stage"].str.contains(stage, case=False, na=False)]

    df = df[["HomeTeam", "AwayTeam", "HomeGoals", "AwayGoals", "season"]].reset_index(drop=True)

    if df.empty:
        raise ValueError("No hay partidos tras aplicar los filtros. Ajusta los parámetros.")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Clase principal
# ──────────────────────────────────────────────────────────────────────────────

class PoissonPredictor:

    MAX_GOALS: int = 10

    def __init__(self, data: pd.DataFrame) -> None:
        self._validate_input(data)
        self.data: pd.DataFrame = data.copy()
        self.attack_strength:  dict[str, float] = {}
        self.defense_strength: dict[str, float] = {}
        self.avg_home_goals:   float = 0.0
        self.avg_away_goals:   float = 0.0
        self.teams:            list[str] = []
        self._train()

    # ── Validación ────────────────────────────────────────────────────────

    def _validate_input(self, data: pd.DataFrame) -> None:
        required = {"HomeTeam", "AwayTeam", "HomeGoals", "AwayGoals"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Columnas faltantes: {missing}")
        if data.empty:
            raise ValueError("El DataFrame no puede estar vacío.")
        if data[["HomeGoals", "AwayGoals"]].lt(0).any().any():
            raise ValueError("Los goles no pueden ser negativos.")

    # ── Entrenamiento ─────────────────────────────────────────────────────

    def _train(self) -> None:
        df = self.data
        self.avg_home_goals = df["HomeGoals"].mean()
        self.avg_away_goals = df["AwayGoals"].mean()
        global_avg = (self.avg_home_goals + self.avg_away_goals) / 2

        self.teams = sorted(
            set(df["HomeTeam"].unique()) | set(df["AwayTeam"].unique())
        )

        for team in self.teams:
            home_mask = df["HomeTeam"] == team
            away_mask = df["AwayTeam"] == team

            goals_scored = np.concatenate([
                df.loc[home_mask, "HomeGoals"].values,
                df.loc[away_mask, "AwayGoals"].values,
            ])
            goals_conceded = np.concatenate([
                df.loc[home_mask, "AwayGoals"].values,
                df.loc[away_mask, "HomeGoals"].values,
            ])

            avg_scored   = goals_scored.mean()   if len(goals_scored)   > 0 else global_avg
            avg_conceded = goals_conceded.mean() if len(goals_conceded) > 0 else global_avg

            self.attack_strength[team]  = avg_scored   / global_avg if global_avg > 0 else 1.0
            self.defense_strength[team] = avg_conceded / global_avg if global_avg > 0 else 1.0

    # ── Búsqueda de equipos ───────────────────────────────────────────────

    def search_team(self, query: str, top_n: int = 5) -> list:
        """
        Busca equipos cuyo nombre contenga el texto (insensible a mayúsculas).

        Parameters
        ----------
        query : str — texto a buscar, ej. "madrid", "city", "milan"
        top_n : int — número máximo de sugerencias

        Returns
        -------
        list[str] : nombres exactos que coinciden con el query
        """
        q = query.lower()
        matches = [t for t in self.teams if q in t.lower()]
        return matches[:top_n]

    # ── Tasas esperadas de goles ──────────────────────────────────────────

    def _expected_goals(self, home_team: str, away_team: str) -> tuple:
        lambda_home = (
            self.attack_strength[home_team]
            * self.defense_strength[away_team]
            * self.avg_home_goals
        )
        lambda_away = (
            self.attack_strength[away_team]
            * self.defense_strength[home_team]
            * self.avg_away_goals
        )
        return lambda_home, lambda_away

    # ── Matriz de probabilidad conjunta ───────────────────────────────────

    def _score_matrix(self, lh: float, la: float) -> np.ndarray:
        goals_range = np.arange(0, self.MAX_GOALS + 1)
        return np.outer(poisson.pmf(goals_range, lh), poisson.pmf(goals_range, la))

    # ── Predicción principal ──────────────────────────────────────────────

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        verbose:   bool = False,
    ) -> dict:

        # Validación con sugerencias
        for team, label in [(home_team, "local"), (away_team, "visitante")]:
            if team not in self.teams:
                suggestions = self.search_team(team.split()[0])
                hint = f"\n  ¿Quisiste decir? {suggestions}" if suggestions else ""
                raise ValueError(
                    f"Equipo {label} '{team}' no encontrado.{hint}\n"
                    f"  Usa search_team('palabra') o league_table() para ver nombres exactos."
                )

        lh, la = self._expected_goals(home_team, away_team)
        matrix = self._score_matrix(lh, la)

        home_win = float(np.tril(matrix, k=-1).sum())
        draw     = float(np.trace(matrix))
        away_win = float(np.triu(matrix, k=1).sum())

        total    = home_win + draw + away_win
        home_win /= total
        draw     /= total
        away_win /= total

        max_idx = np.unravel_index(np.argmax(matrix), matrix.shape)
        score   = f"{max_idx[0]}-{max_idx[1]}"
        pred    = max({"Home Win": home_win, "Draw": draw, "Away Win": away_win}, key=lambda k: {"Home Win": home_win, "Draw": draw, "Away Win": away_win}[k])

        result = {
            "home_team":           home_team,
            "away_team":           away_team,
            "home_win_pct":        round(home_win * 100, 2),
            "draw_pct":            round(draw     * 100, 2),
            "away_win_pct":        round(away_win * 100, 2),
            "expected_home_goals": round(lh, 3),
            "expected_away_goals": round(la, 3),
            "most_likely_score":   score,
            "prediction":          pred,
        }

        if verbose:
            self._print_report(result)

        return result

    # ── Reporte visual ────────────────────────────────────────────────────

    def _print_report(self, r: dict) -> None:
        sep = "─" * 52
        print(f"\n{'═'*52}")
        print(f"    VAR-IA  ·  UEFA Champions League")
        print(f"{'═'*52}")
        print(f"   {r['home_team']}")
        print(f"    {r['away_team']}")
        print(sep)
        print(f"  {'Goles esperados:':<28} {r['expected_home_goals']:.2f}  –  {r['expected_away_goals']:.2f}")
        print(f"  {'Marcador más probable:':<28} {r['most_likely_score']}")
        print(sep)
        bh = "█" * int(r["home_win_pct"] / 5)
        bd = "█" * int(r["draw_pct"]     / 5)
        ba = "█" * int(r["away_win_pct"] / 5)
        print(f"  Victoria local    {bh:<20} {r['home_win_pct']:>6.2f} %")
        print(f"  Empate            {bd:<20} {r['draw_pct']:>6.2f} %")
        print(f"  Victoria visitante{ba:<20} {r['away_win_pct']:>6.2f} %")
        print(sep)
        print(f"    Predicción: {r['prediction'].upper()}")
        print(f"{'═'*52}\n")

    # ── Utilidades ────────────────────────────────────────────────────────

    def team_stats(self, team: str) -> dict:
        """Retorna los índices α y δ de un equipo. Valores > 1.0 = sobre el promedio."""
        if team not in self.teams:
            raise ValueError(f"Equipo '{team}' no encontrado. Usa search_team().")
        return {
            "team":             team,
            "attack_strength":  round(self.attack_strength[team],  4),
            "defense_strength": round(self.defense_strength[team], 4),
        }

    def league_table(self, top_n: Optional[int] = None) -> pd.DataFrame:

        df = self.data
        rows = []
        for t in self.teams:
            matches = int((df["HomeTeam"] == t).sum() + (df["AwayTeam"] == t).sum())
            rows.append({
                "Team":             t,
                "Attack Strength":  round(self.attack_strength[t],  4),
                "Defense Strength": round(self.defense_strength[t], 4),
                "Matches":          matches,
            })
        result = (
            pd.DataFrame(rows)
            .sort_values("Attack Strength", ascending=False)
            .reset_index(drop=True)
        )
        result.index += 1
        return result.head(top_n) if top_n else result


# ──────────────────────────────────────────────────────────────────────────────
# Demo con el CSV real
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    CSV_PATH = "champions_matches_clean.csv"

    # 1. Cargar datos (era moderna: últimas ~25 temporadas)
    print("📂 Cargando champions_matches_clean.csv …")
    df = load_champions_data(CSV_PATH, season_from="1990-91", season_to="2015-16")
    print(f"   ✔ {len(df):,} partidos | {df['season'].nunique()} temporadas | "
          f"{df['HomeTeam'].nunique()} equipos únicos\n")

    # 2. Entrenar
    predictor = PoissonPredictor(df)

    # 3. Tabla de fortalezas
    print("📋 Top 15 – Fortaleza de Ataque (Champions League):")
    print(predictor.league_table(top_n=15).to_string())
    print()

    # 4. Búsqueda de nombres exactos
    print("🔍 Búsqueda de equipos:")
    for q in ["madrid", "bayern", "city", "barcelona", "liverpool"]:
        print(f"  '{q}' → {predictor.search_team(q)}")
    print()

    # 5. Predicciones
    matchups = [
        (predictor.search_team("real madrid")[0], predictor.search_team("bayern")[0]),
        (predictor.search_team("barcelona")[0],   predictor.search_team("ac milan")[0]),
        (predictor.search_team("liverpool")[0],   predictor.search_team("juventus")[0]),
    ]
    for home, away in matchups:
        predictor.predict_match(home, away, verbose=True)