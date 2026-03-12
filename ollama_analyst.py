"""
VAR-IA · Módulo de Análisis con Lenguaje Natural
=================================================
Módulo : ollama_analyst.py
Función: Conecta PoissonPredictor con un LLM local via Ollama para:
           • Interpretar predicciones en lenguaje natural
           • Responder preguntas sobre equipos y estadísticas

Dependencias: ollama  (pip install ollama)
              poisson_predictor (módulo local VAR-IA)

Requisitos previos
──────────────────
1. Tener Ollama instalado: https://ollama.com
2. Tener al menos un modelo descargado:
       ollama pull llama3        (recomendado, ~4.7 GB)
       ollama pull mistral       (alternativa ligera, ~4.1 GB)
       ollama pull gemma2        (buena relación calidad/peso)
3. Ollama debe estar corriendo:
       ollama serve              (o iniciarlo desde la app de escritorio)

100 % offline — ninguna llamada sale de tu máquina.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ollama
from typing import Optional
from poisson_predictor import PoissonPredictor, load_champions_data


# ──────────────────────────────────────────────────────────────────────────────
# Clase principal
# ──────────────────────────────────────────────────────────────────────────────

class VARIAAnalyst:
    """
    Analista de lenguaje natural para VAR-IA.

    Combina las predicciones numéricas de PoissonPredictor con un LLM local
    (via Ollama) para ofrecer dos capacidades principales:

        1. interpret_prediction()  → análisis narrativo de un partido
        2. ask()                   → chat libre sobre equipos y estadísticas

    Uso rápido
    ----------
    >>> analyst = VARIAAnalyst(predictor, model="llama3")
    >>> analyst.interpret_prediction("Real Madrid CF", "FC Barcelona")
    >>> analyst.ask("¿Cuál es el equipo con mejor defensa en la historia de la UCL?")
    """

    # System prompt base: define el rol del LLM dentro de VAR-IA
    SYSTEM_PROMPT = """Eres VAR-IA, un asistente experto en análisis de fútbol de la UEFA Champions League.
Tienes acceso a datos históricos reales de partidos desde 1955 hasta 2016.
Tu rol es interpretar predicciones estadísticas basadas en el Modelo de Poisson
y responder preguntas sobre equipos, rendimiento histórico y estadísticas de la competición.

Directrices:
- Responde SIEMPRE en español, de forma clara y accesible para el usuario final.
- Cuando interpretes una predicción, explica el significado de los números de forma intuitiva.
- Sé objetivo: si hay incertidumbre, dilo claramente.
- No inventes datos que no se te hayan proporcionado.
- Sé conciso: máximo 3-4 párrafos por respuesta."""

    def __init__(
        self,
        predictor: PoissonPredictor,
        model:     str = "llama3",
    ) -> None:
        """
        Parameters
        ----------
        predictor : PoissonPredictor
            Instancia ya entrenada con el histórico de partidos.
        model : str
            Nombre del modelo Ollama a usar (ej. "llama3", "mistral", "gemma2").
            Debe estar descargado localmente con: ollama pull <modelo>
        """
        self.predictor = predictor
        self.model     = model
        self._chat_history: list[dict] = []   # historial para conversación multi-turno

        self._verify_ollama_connection()

    # ──────────────────────────────────────────────────────────────────────
    # Verificación de conexión con Ollama
    # ──────────────────────────────────────────────────────────────────────

    def _verify_ollama_connection(self) -> None:
        """
        Verifica que Ollama esté activo y que el modelo solicitado esté disponible.

        Raises
        ------
        ConnectionError  si Ollama no está corriendo.
        ValueError       si el modelo no está descargado.
        """
        try:
            available = [m.model for m in ollama.list().models]
        except Exception:
            raise ConnectionError(
                "\n❌ No se puede conectar con Ollama.\n"
                "   Asegúrate de que esté corriendo:\n"
                "     • macOS/Linux: ejecuta 'ollama serve' en la terminal\n"
                "     • Windows:     abre la app Ollama desde el menú inicio\n"
                f"   Luego descarga el modelo: ollama pull {self.model}"
            )

        # Verificar que el modelo exacto (o con tag) esté disponible
        model_base = self.model.split(":")[0]
        matches    = [m for m in available if m.startswith(model_base)]

        if not matches:
            models_str = "\n     ".join(available) if available else "(ninguno descargado)"
            raise ValueError(
                f"\n❌ Modelo '{self.model}' no encontrado en Ollama.\n"
                f"   Descárgalo con: ollama pull {self.model}\n"
                f"   Modelos disponibles actualmente:\n     {models_str}"
            )

        print(f"✅ Ollama conectado  |  Modelo: {self.model}")

    # ──────────────────────────────────────────────────────────────────────
    # Construcción de contexto estadístico
    # ──────────────────────────────────────────────────────────────────────

    def _build_match_context(self, home_team: str, away_team: str) -> str:
        """
        Genera un bloque de texto estructurado con todos los datos estadísticos
        del partido y de ambos equipos para pasarle al LLM como contexto.
        """
        pred  = self.predictor.predict_match(home_team, away_team)
        stats_home = self.predictor.team_stats(home_team)
        stats_away = self.predictor.team_stats(away_team)

        df = self.predictor.data
        matches_home = int((df["HomeTeam"] == home_team).sum() + (df["AwayTeam"] == home_team).sum())
        matches_away = int((df["HomeTeam"] == away_team).sum() + (df["AwayTeam"] == away_team).sum())

        # Historial directo entre los dos equipos
        h2h = df[
            ((df["HomeTeam"] == home_team) & (df["AwayTeam"] == away_team)) |
            ((df["HomeTeam"] == away_team) & (df["AwayTeam"] == home_team))
        ]
        h2h_summary = f"{len(h2h)} enfrentamientos directos en el histórico"
        if not h2h.empty:
            hg = h2h.loc[df["HomeTeam"] == home_team, "HomeGoals"].sum() + \
                 h2h.loc[df["AwayTeam"] == home_team, "AwayGoals"].sum()
            ag = h2h.loc[df["HomeTeam"] == away_team, "HomeGoals"].sum() + \
                 h2h.loc[df["AwayTeam"] == away_team, "AwayGoals"].sum()
            h2h_summary += f" — Goles totales: {home_team} {int(hg)} vs {away_team} {int(ag)}"

        context = f"""
=== DATOS DEL PARTIDO ===
Local    : {home_team}
Visitante: {away_team}

=== PREDICCIÓN (Modelo de Poisson) ===
Goles esperados     : {pred['expected_home_goals']} (local) – {pred['expected_away_goals']} (visitante)
Marcador más probable: {pred['most_likely_score']}
Victoria local      : {pred['home_win_pct']} %
Empate              : {pred['draw_pct']} %
Victoria visitante  : {pred['away_win_pct']} %
Predicción final    : {pred['prediction']}

=== FORTALEZAS (1.0 = promedio de la Champions League) ===
{home_team}:
  Ataque  α = {stats_home['attack_strength']}   (> 1.0 = ataque sobre el promedio)
  Defensa δ = {stats_home['defense_strength']}  (< 1.0 = defensa sobre el promedio)
  Partidos en el histórico: {matches_home}

{away_team}:
  Ataque  α = {stats_away['attack_strength']}
  Defensa δ = {stats_away['defense_strength']}
  Partidos en el histórico: {matches_away}

=== HISTORIAL DIRECTO ===
{h2h_summary}
""".strip()

        return context

    def _build_league_context(self) -> str:
        """Genera un resumen estadístico general de la liga para el LLM."""
        df  = self.predictor.data
        top = self.predictor.league_table(top_n=10)

        return f"""
=== CONTEXTO GENERAL — UEFA Champions League ===
Temporadas cubiertas : {df['season'].min()} → {df['season'].max()}
Total de partidos    : {len(df):,}
Equipos únicos       : {df['HomeTeam'].nunique()}
Promedio goles/partido (local)    : {self.predictor.avg_home_goals:.2f}
Promedio goles/partido (visitante): {self.predictor.avg_away_goals:.2f}

Top 10 equipos por Fortaleza de Ataque:
{top[['Team','Attack Strength','Defense Strength','Matches']].to_string()}
""".strip()

    # ──────────────────────────────────────────────────────────────────────
    # Método 1: Interpretar una predicción
    # ──────────────────────────────────────────────────────────────────────

    def interpret_prediction(
        self,
        home_team: str,
        away_team: str,
        stream:    bool = True,
    ) -> str:
        """
        Genera un análisis narrativo en lenguaje natural de la predicción
        de un partido entre dos equipos.

        Parameters
        ----------
        home_team : str  — equipo local  (nombre exacto del histórico)
        away_team : str  — equipo visitante
        stream    : bool — si True, imprime la respuesta en tiempo real (efecto typing)

        Returns
        -------
        str : texto completo del análisis generado por el LLM
        """
        context = self._build_match_context(home_team, away_team)

        prompt = f"""Analiza el siguiente partido de UEFA Champions League basándote
en los datos estadísticos proporcionados por el sistema VAR-IA.

{context}

Por favor:
1. Interpreta las probabilidades de forma intuitiva para el usuario.
2. Explica qué significan las fortalezas de ataque y defensa de cada equipo.
3. Comenta brevemente el historial directo si es relevante.
4. Concluye con una recomendación clara sobre el resultado más probable."""

        return self._query_ollama(prompt, stream=stream)

    # ──────────────────────────────────────────────────────────────────────
    # Método 2: Chat libre sobre equipos y estadísticas
    # ──────────────────────────────────────────────────────────────────────

    def ask(
        self,
        question:    str,
        stream:      bool = True,
        with_context: bool = True,
    ) -> str:
        """
        Responde preguntas en lenguaje natural sobre equipos y estadísticas
        de la Champions League usando el histórico de datos reales.

        Mantiene historial de conversación para preguntas de seguimiento.

        Parameters
        ----------
        question     : str  — pregunta en lenguaje natural
        stream       : bool — imprime respuesta en tiempo real
        with_context : bool — incluye estadísticas globales como contexto

        Returns
        -------
        str : respuesta del LLM

        Ejemplos
        --------
        >>> analyst.ask("¿Qué equipo tiene mejor defensa histórica en la UCL?")
        >>> analyst.ask("¿Cómo se compara el ataque del Madrid con el del Barça?")
        >>> analyst.ask("¿Cuántos partidos tiene el Bayern en el histórico?")
        """
        # Añadir contexto estadístico en el primer turno o si se solicita
        if with_context and not self._chat_history:
            league_ctx = self._build_league_context()
            enriched_question = f"""Contexto estadístico del sistema VAR-IA:
{league_ctx}

Pregunta del usuario: {question}"""
        else:
            enriched_question = question

        # Añadir al historial y enviar
        self._chat_history.append({"role": "user", "content": enriched_question})
        response = self._query_ollama_chat(stream=stream)
        self._chat_history.append({"role": "assistant", "content": response})

        return response

    def clear_history(self) -> None:
        """Limpia el historial de conversación para iniciar un nuevo hilo."""
        self._chat_history = []
        print("🗑  Historial de conversación limpiado.")

    # ──────────────────────────────────────────────────────────────────────
    # Comunicación con Ollama
    # ──────────────────────────────────────────────────────────────────────

    def _query_ollama(self, prompt: str, stream: bool = True) -> str:
        """Llamada simple (single-turn) a Ollama."""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]

        if stream:
            print("\n🤖 VAR-IA Analyst:\n")
            full_response = ""
            for chunk in ollama.chat(model=self.model, messages=messages, stream=True):
                token = chunk["message"]["content"]
                print(token, end="", flush=True)
                full_response += token
            print("\n")
            return full_response
        else:
            response = ollama.chat(model=self.model, messages=messages)
            return response["message"]["content"]

    def _query_ollama_chat(self, stream: bool = True) -> str:
        """Llamada multi-turno a Ollama usando el historial completo."""
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}] + self._chat_history

        if stream:
            print("\n🤖 VAR-IA Analyst:\n")
            full_response = ""
            for chunk in ollama.chat(model=self.model, messages=messages, stream=True):
                token = chunk["message"]["content"]
                print(token, end="", flush=True)
                full_response += token
            print("\n")
            return full_response
        else:
            response = ollama.chat(model=self.model, messages=messages)
            return response["message"]["content"]


# ──────────────────────────────────────────────────────────────────────────────
# Demo de integración completa
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── 1. Cargar datos y entrenar el predictor ───────────────────────────────
    print("📂 Iniciando VAR-IA …")
    from poisson_predictor import load_champions_data, PoissonPredictor

    df        = load_champions_data("champions_matches_clean.csv", season_from="1990-91")
    predictor = PoissonPredictor(df)
    print(f"   ✔ {len(df):,} partidos cargados\n")

    # ── 2. Conectar con Ollama ────────────────────────────────────────────────
    # Cambia "llama3" por el modelo que tengas descargado:
    #   ollama list   →  muestra tus modelos disponibles
    analyst = VARIAAnalyst(predictor, model="llama3")

    # ── 3. Interpretar una predicción ─────────────────────────────────────────
    home = predictor.search_team("real madrid")[0]   # "Real Madrid CF"
    away = predictor.search_team("barcelona")[0]     # "FC Barcelona"

    print(f"\n{'─'*52}")
    print(f"  Análisis: {home} vs {away}")
    print(f"{'─'*52}")
    analyst.interpret_prediction(home, away)

    # ── 4. Chat libre sobre estadísticas ─────────────────────────────────────
    print(f"\n{'─'*52}")
    print("  Sesión de preguntas y respuestas")
    print(f"{'─'*52}")

    analyst.ask("¿Qué equipo tiene la mejor defensa histórica en la Champions League?")
    analyst.ask("¿Y comparado con el Bayern München?")   # pregunta de seguimiento

    # ── 5. Limpiar historial para una nueva sesión ────────────────────────────
    analyst.clear_history()
    analyst.ask("¿Cuántos goles en promedio se marcan por partido en la UCL?")