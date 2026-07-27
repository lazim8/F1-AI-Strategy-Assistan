from typing import Dict, Any, Optional
import numpy as np

from src.utils.logger import get_logger

logger = get_logger("F1-AI.StrategyEngine")


class StrategyEngine:
    """
    Intelligent Formula 1 Race Strategy Recommendation Engine.
    
    Evaluates real-time race parameters (current lap, tyre compound, tyre age, position,
    predicted pace, track temperature) to recommend pit window timing, expected post-pit position,
    tyre degradation penalty, and a decision confidence score.
    """

    TYRE_MAX_OPTIMAL_LIFE = {
        "SOFT": 18,
        "MEDIUM": 28,
        "HARD": 38,
        "INTERMEDIATE": 25,
        "WET": 25,
    }

    TYRE_DEG_SLOPE = {
        "SOFT": 0.10,        # ~0.10s degradation per lap
        "MEDIUM": 0.06,      # ~0.06s degradation per lap
        "HARD": 0.04,        # ~0.04s degradation per lap
        "INTERMEDIATE": 0.08,
        "WET": 0.08,
    }

    def __init__(self, pit_loss_default_seconds: float = 22.0) -> None:
        self.pit_loss_default_seconds = pit_loss_default_seconds

    def evaluate_strategy(
        self,
        current_lap: int,
        current_tyre: str,
        tyre_age: int,
        current_position: int,
        predicted_lap_time: float,
        track_temp: float = 35.0,
        total_race_laps: int = 57,
        gap_to_behind_seconds: float = 4.0,
    ) -> Dict[str, Any]:
        """
        Calculates race strategy decision recommendation.

        Args:
            current_lap: Current lap number in race.
            current_tyre: Tyre compound name ('SOFT', 'MEDIUM', 'HARD', etc.).
            tyre_age: Number of laps driven on current tyre set.
            current_position: Driver's current track position (e.g. 1 to 20).
            predicted_lap_time: Model predicted next lap time (seconds).
            track_temp: Track temperature in Celsius.
            total_race_laps: Total laps in the Grand Prix.
            gap_to_behind_seconds: Gap to car behind in seconds.

        Returns:
            Dictionary containing recommendation, confidence, expected post-pit position,
            tyre degradation loss, and detailed rationale.
        """
        compound = str(current_tyre).upper().strip()
        max_life = self.TYRE_MAX_OPTIMAL_LIFE.get(compound, 25)
        deg_slope = self.TYRE_DEG_SLOPE.get(compound, 0.06)

        # 1. Thermal & Track Temperature Multiplier
        temp_factor = 1.0 + max(0.0, (track_temp - 30.0) * 0.015)
        effective_deg = deg_slope * temp_factor

        # 2. Cumulative Degradation Loss (seconds)
        tyre_deg_loss = round(tyre_age * effective_deg, 3)

        # 3. Remaining Laps in Race
        laps_remaining = max(0, total_race_laps - current_lap)

        # 4. Projected Lap Loss over next 5 laps if staying out
        projected_5lap_loss = sum((tyre_age + i) * effective_deg for i in range(1, 6))

        # 5. Expected Position After Pit Stop (Estimating 1 position lost per 2.8s gap)
        positions_lost = int(np.round(self.pit_loss_default_seconds / max(2.5, gap_to_behind_seconds)))
        expected_post_pit_pos = min(20, current_position + max(1, positions_lost))

        # 6. Recommendation & Confidence Logic
        recommendation = "Stay Out"
        confidence = 0.85
        rationale = ""

        if laps_remaining == 0:
            recommendation = "Stay Out"
            confidence = 1.0
            rationale = "Final lap of the race. Maintain position to the checkered flag."

        elif tyre_age >= max_life:
            # Over optimal tyre life -> High risk of tyre cliff
            recommendation = "Pit Now"
            confidence = min(0.98, 0.75 + (tyre_age - max_life) * 0.05)
            rationale = (
                f"Current {compound} tyres have reached {tyre_age} laps (optimal limit: {max_life} laps). "
                f"Thermal degradation penalty is +{tyre_deg_loss:.2f}s/lap. Pit immediately to avoid severe tyre cliff."
            )

        elif projected_5lap_loss > self.pit_loss_default_seconds and laps_remaining >= 8:
            # Projected cumulative degradation exceeds pit loss penalty
            recommendation = "Pit Now"
            confidence = 0.90
            rationale = (
                f"Projected 5-lap pace degradation (+{projected_5lap_loss:.2f}s) exceeds pit stop loss delta ({self.pit_loss_default_seconds}s). "
                f"Undercutting now will yield net lap time gain."
            )

        elif tyre_age >= (max_life - 4) and laps_remaining >= 6:
            # Entering pit window in X laps
            laps_to_pit = max(1, max_life - tyre_age)
            recommendation = f"Pit in {laps_to_pit} lap{'s' if laps_to_pit > 1 else ''}"
            confidence = 0.80
            rationale = (
                f"Tyres are approaching wear limit ({tyre_age}/{max_life} laps). "
                f"Prepare pit crew and execute pit stop in {laps_to_pit} lap(s)."
            )

        else:
            # Tyres performing within optimal window
            recommendation = "Stay Out"
            confidence = round(max(0.70, 0.95 - (tyre_age / max_life) * 0.25), 2)
            rationale = (
                f"Tyres are performing well ({tyre_age}/{max_life} laps). "
                f"Current degradation penalty (+{tyre_deg_loss:.2f}s/lap) is within acceptable stint limits. Maintain pace."
            )

        result = {
            "recommendation": recommendation,
            "confidence_score": round(confidence, 2),
            "confidence_percentage": f"{int(confidence * 100)}%",
            "expected_post_pit_position": expected_post_pit_pos,
            "tyre_degradation_loss_seconds": tyre_deg_loss,
            "predicted_next_lap_time": round(predicted_lap_time, 3),
            "rationale": rationale,
        }

        logger.info(f"Strategy Recommendation: {recommendation} (Confidence: {result['confidence_percentage']})")
        return result
