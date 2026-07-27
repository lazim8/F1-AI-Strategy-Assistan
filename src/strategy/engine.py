from typing import Dict, Any, Optional, Union
import numpy as np

from src.utils.logger import get_logger

logger = get_logger("F1-AI.StrategyEngine")


class StrategyEngine:
    """
    Intelligent Formula 1 Race Strategy Recommendation Engine.
    
    Evaluates multi-factor race state:
    - Predicted Lap Time & Tyre Degradation Trend
    - Current Stint & Tyre Compound Age
    - Weather (AirTemp, TrackTemp, Humidity, Rainfall)
    - Track Status (Green Flag, Safety Car '4', VSC '6', Yellow Flag)
    - Current Position & Competitor Gaps (GapToCarAhead, GapToCarBehind)
    
    Returns structured recommendations with quantitative time gain (+sec), time loss (-sec),
    confidence score (0-100%), explainable step-by-step reasoning, and an alternative strategy.
    """

    TYRE_MAX_OPTIMAL_LIFE: Dict[str, int] = {
        "SOFT": 18,
        "MEDIUM": 28,
        "HARD": 38,
        "INTERMEDIATE": 25,
        "WET": 25,
    }

    TYRE_DEG_SLOPE: Dict[str, float] = {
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
        predicted_lap_time: float,
        tyre_degradation_trend: Optional[float] = None,
        current_stint: int = 1,
        current_tyre: str = "MEDIUM",
        tyre_age: int = 15,
        weather: Optional[Dict[str, float]] = None,
        track_status: str = "1",
        current_position: int = 2,
        gap_to_car_ahead: float = 2.5,
        gap_to_car_behind: float = 4.0,
        current_lap: int = 22,
        total_race_laps: int = 57,
        track_temp: float = 35.0,
    ) -> Dict[str, Any]:
        """
        Calculates dynamic multi-factor race strategy recommendation.

        Args:
            predicted_lap_time: Model predicted next lap time (seconds).
            tyre_degradation_trend: Rate of lap time degradation per lap (sec/lap).
            current_stint: Stint number in race.
            current_tyre: Tyre compound name ('SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET').
            tyre_age: Laps driven on current tyre set.
            weather: Dictionary containing AirTemp, TrackTemp, Humidity, Rainfall.
            track_status: FastF1 track status string ('1'=Green, '4'=SC, '6'=VSC).
            current_position: Driver's track position (1-20).
            gap_to_car_ahead: Distance in seconds to car ahead.
            gap_to_car_behind: Distance in seconds to car behind.
            current_lap: Current lap number.
            total_race_laps: Total laps in Grand Prix.
            track_temp: Track temperature in Celsius.

        Returns:
            Dictionary containing:
            - recommendation
            - confidence_score
            - confidence_percentage
            - expected_time_gain_seconds
            - expected_time_loss_seconds
            - expected_post_pit_position
            - reasoning
            - alternative_strategy
        """
        compound = str(current_tyre).upper().strip()
        max_life = self.TYRE_MAX_OPTIMAL_LIFE.get(compound, 25)
        
        if tyre_degradation_trend is not None and tyre_degradation_trend > 0:
            deg_slope = tyre_degradation_trend
        else:
            deg_slope = self.TYRE_DEG_SLOPE.get(compound, 0.06)

        # Parse Weather & Track Status Inputs
        weather_dict = weather or {}
        t_temp = weather_dict.get("TrackTemp", track_temp)
        rainfall = weather_dict.get("Rainfall", 0.0)

        ts = str(track_status).strip()
        is_sc = "4" in ts
        is_vsc = "6" in ts

        # 1. Dynamic Pit Stop Time Loss Penalty
        if is_sc:
            pit_loss = 10.5  # Safety Car time savings (~52% reduction in pit loss)
        elif is_vsc:
            pit_loss = 13.0  # Virtual Safety Car time savings (~41% reduction)
        else:
            pit_loss = self.pit_loss_default_seconds  # Normal Green Flag pit loss (~22.0s)

        # 2. Thermal & Track Temperature Multiplier
        temp_factor = 1.0 + max(0.0, (t_temp - 30.0) * 0.015)
        effective_deg = deg_slope * temp_factor

        # 3. Projected Stint Degradation & Time Loss
        laps_remaining = max(0, total_race_laps - current_lap)
        
        # Projected cumulative lap loss over next 5 laps if staying out
        projected_5lap_loss = round(sum((tyre_age + i) * effective_deg for i in range(1, 6)), 2)

        # Expected Fresh Tyre Pace Delta (~1.2s faster on fresh compound)
        fresh_pace_advantage = 1.20
        projected_5lap_gain = round(sum(fresh_pace_advantage + (i * 0.02) for i in range(1, 6)), 2)

        # Net time gain (+seconds) over next 5-10 laps by pitting
        net_time_gain = round(projected_5lap_loss + projected_5lap_gain - (pit_loss if not (is_sc or is_vsc) else pit_loss * 0.5), 2)
        net_time_gain = max(0.0, net_time_gain)

        # 4. Expected Track Position After Pit Stop
        positions_lost = int(np.round(pit_loss / max(2.5, gap_to_car_behind)))
        expected_post_pit_pos = min(20, current_position + max(1, positions_lost))

        # 5. Dynamic Recommendation, Confidence & Reasoning Engine
        recommendation = "Stay Out"
        confidence = 0.85
        reasoning_list = []
        alt_strat = ""

        # Scenario A: Rain / Wet Weather Crossover
        if rainfall > 0 and compound not in ["INTERMEDIATE", "WET"]:
            recommendation = "Pit Now for Intermediates"
            confidence = 0.95
            net_time_gain = round(15.0 + laps_remaining * 1.5, 1)
            reasoning_list.append(f"Rainfall detected ({rainfall}mm). Slicks are losing ~3-5s per lap in wet conditions.")
            reasoning_list.append("Switching immediately to Intermediate tyres yields massive net time gain.")
            alt_strat = "Stay Out 1 more lap to verify track wetness before pitting."

        # Scenario B: Active Safety Car or VSC (Opportunity Pit Window)
        elif (is_sc or is_vsc) and tyre_age >= 8 and laps_remaining >= 5:
            recommendation = f"Pit Now under {'Safety Car' if is_sc else 'VSC'}"
            confidence = 0.92
            net_time_gain = round(pit_loss * 0.6 + projected_5lap_loss, 2)
            reasoning_list.append(
                f"{'Safety Car' if is_sc else 'VSC'} active on track! Pit lane loss penalty is reduced from {self.pit_loss_default_seconds}s to {pit_loss}s."
            )
            reasoning_list.append(
                f"Pitting now saves {round(self.pit_loss_default_seconds - pit_loss, 1)} seconds compared to a Green Flag stop."
            )
            alt_strat = f"Stay Out under {'SC' if is_sc else 'VSC'} to prioritize track position if track position is critical."

        # Scenario C: Severe Tyre Degradation Cliff
        elif tyre_age >= max_life and laps_remaining >= 3:
            recommendation = "Pit Now"
            confidence = min(0.98, 0.75 + (tyre_age - max_life) * 0.05)
            reasoning_list.append(f"Current {compound} tyres have reached {tyre_age} laps (optimal limit: {max_life} laps).")
            reasoning_list.append(f"Degradation trend is {effective_deg:.3f}s/lap. Projected 5-lap pace loss is +{projected_5lap_loss}s.")
            reasoning_list.append(f"Expected re-entry position will be P{expected_post_pit_pos} with clean track ahead.")
            alt_strat = "Stay Out for 2 more laps to attempt an overcut if car ahead pits first."

        # Scenario D: Approaching Pit Window
        elif tyre_age >= (max_life - 4) and laps_remaining >= 6:
            laps_to_pit = max(1, max_life - tyre_age)
            recommendation = f"Pit in {laps_to_pit} lap{'s' if laps_to_pit > 1 else ''}"
            confidence = 0.82
            reasoning_list.append(f"Tyres are approaching wear limit ({tyre_age}/{max_life} laps).")
            reasoning_list.append(f"Gap to car behind ({gap_to_car_behind:.1f}s) provides a safe re-entry window around P{expected_post_pit_pos}.")
            alt_strat = "Execute Undercut 1 lap earlier to jump car ahead."

        # Scenario E: Final Lap of Race
        elif laps_remaining <= 1:
            recommendation = "Stay Out"
            confidence = 1.0
            net_time_gain = 0.0
            reasoning_list.append("Final lap of the Grand Prix. Maintain position to the checkered flag.")
            alt_strat = "Defend track position into turn 1."

        # Scenario F: Optimal Tyres (Green Flag Racing)
        else:
            recommendation = "Stay Out"
            confidence = round(max(0.70, 0.95 - (tyre_age / max_life) * 0.25), 2)
            net_time_gain = 0.0
            reasoning_list.append(f"Tyres are operating within optimal performance window ({tyre_age}/{max_life} laps).")
            reasoning_list.append(f"Predicted next lap time is {predicted_lap_time:.3f}s with a mild degradation trend (+{effective_deg:.3f}s/lap).")
            reasoning_list.append(f"Current pit stop time loss ({pit_loss}s) exceeds pace degradation gain.")
            alt_strat = "Extend stint by 4 laps to target 1-stop strategy and cover potential late Safety Car."

        result = {
            "recommendation": recommendation,
            "confidence_score": round(confidence, 2),
            "confidence_percentage": f"{int(confidence * 100)}%",
            "expected_time_gain_seconds": round(net_time_gain, 2),
            "expected_time_loss_seconds": round(pit_loss, 2),
            "expected_post_pit_position": expected_post_pit_pos,
            "predicted_next_lap_time": round(predicted_lap_time, 3),
            "reasoning": " ".join(reasoning_list),
            "alternative_strategy": alt_strat,
        }

        logger.info(f"Multi-Factor Strategy Recommendation: {recommendation} (Confidence: {result['confidence_percentage']})")
        return result
