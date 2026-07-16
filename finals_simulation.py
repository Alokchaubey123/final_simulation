

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from dataclasses import dataclass
from typing import Tuple, Dict, List
import json
from datetime import datetime

DEFAULT_SEED = 2026
DEFAULT_N_SIMULATIONS = 100000
BASE_LAMBDA = 1.35
DEFENCE_FLOOR = 0.30

TEAMS_DATA = {
    "Spain": {
        "GF": 11,
        "GA": 1,
        "MP": 6,
        "flag": "🇪🇸"
    },
    "Argentina": {
        "GF": 17,
        "GA": 6,
        "MP": 6,
        "flag": "🇦🇷"
    }
}

FINAL_MATCHUP = ("Spain", "Argentina")

@dataclass
class TeamMetrics:
    name: str
    GF: int
    GA: int
    MP: int
    GF_pg: float
    GA_pg: float
    AttackStrength: float
    DefenceWeakness: float

@dataclass
class MatchResult:
    goals_a: int
    goals_b: int
    winner: str
    went_to_pens: bool

@dataclass
class SimulationResult:
    team_a: str
    team_b: str
    n_simulations: int
    seed: int
    team_a_xG: float
    team_b_xG: float
    team_a_avg_goals: float
    team_b_avg_goals: float
    team_a_wins: int
    team_b_wins: int
    team_a_win_pct: float
    team_b_win_pct: float
    pens_pct: float
    predicted_champion: str
    goal_dist_a: List[float]
    goal_dist_b: List[float]
    score_matrix: np.ndarray
    margin_dist: Dict[int, float]
    sample_matches: List[MatchResult]

class WorldCupSimulator:
    def __init__(self, teams_data: Dict, seed: int = DEFAULT_SEED):
        self.teams_data = teams_data
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.metrics = self._compute_team_metrics()
    
    def _compute_team_metrics(self) -> Dict[str, TeamMetrics]:
        df = pd.DataFrame.from_dict(self.teams_data, orient="index")
        df.index.name = "Team"
        df["GF_pg"] = df["GF"] / df["MP"]
        df["GA_pg"] = df["GA"] / df["MP"]
        avg_gf_pg = df["GF_pg"].mean()
        avg_ga_pg = df["GA_pg"].mean()
        df["AttackStrength"] = df["GF_pg"] / avg_gf_pg
        df["DefenceWeakness"] = (df["GA_pg"] / avg_ga_pg).clip(lower=DEFENCE_FLOOR)
        
        metrics = {}
        for team_name, row in df.iterrows():
            metrics[team_name] = TeamMetrics(
                name=team_name,
                GF=int(row["GF"]),
                GA=int(row["GA"]),
                MP=int(row["MP"]),
                GF_pg=row["GF_pg"],
                GA_pg=row["GA_pg"],
                AttackStrength=row["AttackStrength"],
                DefenceWeakness=row["DefenceWeakness"]
            )
        return metrics
    
    def _expected_goals(self, team_a: str, team_b: str) -> Tuple[float, float]:
        m_a = self.metrics[team_a]
        m_b = self.metrics[team_b]
        lambda_a = BASE_LAMBDA * m_a.AttackStrength * m_b.DefenceWeakness
        lambda_b = BASE_LAMBDA * m_b.AttackStrength * m_a.DefenceWeakness
        return lambda_a, lambda_b
    
    def _penalty_win_probability(self, team_a: str, team_b: str) -> float:
        m_a = self.metrics[team_a]
        m_b = self.metrics[team_b]
        balance_a = m_a.AttackStrength / m_a.DefenceWeakness
        balance_b = m_b.AttackStrength / m_b.DefenceWeakness
        return balance_a / (balance_a + balance_b)
    
    def _simulate_single_match(self, team_a: str, team_b: str) -> MatchResult:
        lambda_a, lambda_b = self._expected_goals(team_a, team_b)
        goals_a = self.rng.poisson(lambda_a)
        goals_b = self.rng.poisson(lambda_b)
        went_to_pens = False
        
        if goals_a > goals_b:
            winner = team_a
        elif goals_b > goals_a:
            winner = team_b
        else:
            went_to_pens = True
            p_a = self._penalty_win_probability(team_a, team_b)
            winner = team_a if self.rng.random() < p_a else team_b
            
        return MatchResult(
            goals_a=goals_a,
            goals_b=goals_b,
            winner=winner,
            went_to_pens=went_to_pens
        )
    
    def simulate_final(self, team_a: str, team_b: str, n_simulations: int = DEFAULT_N_SIMULATIONS) -> SimulationResult:
        self.rng = np.random.default_rng(self.seed)
        lambda_a, lambda_b = self._expected_goals(team_a, team_b)
        wins = {team_a: 0, team_b: 0}
        draws_to_pens = 0
        total_goals_a = 0
        total_goals_b = 0
        goal_freq_a = [0] * 9
        goal_freq_b = [0] * 9
        score_matrix = np.zeros((7, 7), dtype=int)
        margin_counts = {}
        sample_matches = []
        
        for i in range(n_simulations):
            result = self._simulate_single_match(team_a, team_b)
            wins[result.winner] += 1
            total_goals_a += result.goals_a
            total_goals_b += result.goals_b
            if result.went_to_pens:
                draws_to_pens += 1
            goal_freq_a[min(result.goals_a, 8)] += 1
            goal_freq_b[min(result.goals_b, 8)] += 1
            score_matrix[min(result.goals_a, 6), min(result.goals_b, 6)] += 1
            margin = result.goals_a - result.goals_b
            margin_counts[margin] = margin_counts.get(margin, 0) + 1
            if i < 50:
                sample_matches.append(result)
                
        goal_dist_a = [round(c / n_simulations * 100, 2) for c in goal_freq_a]
        goal_dist_b = [round(c / n_simulations * 100, 2) for c in goal_freq_b]
        margin_dist = {k: round(v / n_simulations * 100, 2) for k, v in sorted(margin_counts.items())}
        score_matrix_pct = score_matrix / n_simulations * 100
        predicted_champion = team_a if wins[team_a] >= wins[team_b] else team_b
        
        return SimulationResult(
            team_a=team_a,
            team_b=team_b,
            n_simulations=n_simulations,
            seed=self.seed,
            team_a_xG=round(lambda_a, 4),
            team_b_xG=round(lambda_b, 4),
            team_a_avg_goals=round(total_goals_a / n_simulations, 2),
            team_b_avg_goals=round(total_goals_b / n_simulations, 2),
            team_a_wins=wins[team_a],
            team_b_wins=wins[team_b],
            team_a_win_pct=round(wins[team_a] / n_simulations * 100, 2),
            team_b_win_pct=round(wins[team_b] / n_simulations * 100, 2),
            pens_pct=round(draws_to_pens / n_simulations * 100, 2),
            predicted_champion=predicted_champion,
            goal_dist_a=goal_dist_a,
            goal_dist_b=goal_dist_b,
            score_matrix=score_matrix_pct,
            margin_dist=margin_dist,
            sample_matches=sample_matches
        )

def print_results(result: SimulationResult, teams_data: Dict):
    print("\n" + "═" * 70)
    print("   FIFA WORLD CUP 2026 FINAL — MONTE CARLO SIMULATION RESULTS")
    print("═" * 70)
    flag_a = teams_data[result.team_a].get("flag", "")
    flag_b = teams_data[result.team_b].get("flag", "")
    print(f"\n   {flag_a} {result.team_a}  vs  {result.team_b} {flag_b}")
    print(f"   Simulations: {result.n_simulations:,}  |  Seed: {result.seed}")
    print("-" * 70)
    print(f"\n   {'METRIC':<25} {result.team_a:>15} {result.team_b:>15}")
    print("   " + "-" * 55)
    print(f"   {'Win Probability':<25} {result.team_a_win_pct:>14.2f}% {result.team_b_win_pct:>14.2f}%")
    print(f"   {'Total Wins':<25} {result.team_a_wins:>15,} {result.team_b_wins:>15,}")
    print(f"   {'Expected Goals (xG)':<25} {result.team_a_xG:>15.2f} {result.team_b_xG:>15.2f}")
    print(f"   {'Avg Goals (Simulated)':<25} {result.team_a_avg_goals:>15.2f} {result.team_b_avg_goals:>15.2f}")
    print(f"   {'Penalty Shootout %':<25} {result.pens_pct:>15.2f}%")
    champ_flag = teams_data[result.predicted_champion].get("flag", "")
    print("\n" + "═" * 70)
    print(f"   🏆 PREDICTED CHAMPION: {champ_flag} {result.predicted_champion.upper()} 🏆")
    print("═" * 70)
    print("\n   📺 SAMPLE MATCH RESULTS (first 10):")
    print("   " + "-" * 40)
    for i, match in enumerate(result.sample_matches[:10]):
        pens_str = " (PKs)" if match.went_to_pens else ""
        winner_flag = teams_data[match.winner].get("flag", "")
        print(f"   Match {i+1:2}: {result.team_a} {match.goals_a} - {match.goals_b} {result.team_b}{pens_str} → {winner_flag} {match.winner}")

def plot_results(result: SimulationResult, teams_data: Dict, save_path: str = None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"FIFA World Cup 2026 Final Simulation\n{result.team_a} vs {result.team_b} — {result.n_simulations:,} Iterations",
                 fontsize=14, fontweight='bold')
    colors = ['#39ff14', '#00d4ff']
    
    ax1 = axes[0, 0]
    teams = [result.team_a, result.team_b]
    win_pcts = [result.team_a_win_pct, result.team_b_win_pct]
    bars = ax1.barh(teams, win_pcts, color=colors, edgecolor='white', linewidth=1.5)
    ax1.set_xlabel("Win Probability (%)")
    ax1.set_title("Win Probability", fontweight='bold')
    ax1.set_xlim(0, 110)
    for bar, pct in zip(bars, win_pcts):
        ax1.text(pct + 1, bar.get_y() + bar.get_height()/2, f"{pct:.1f}%", 
                 va='center', fontweight='bold', fontsize=11)
    ax1.axvline(x=50, color='gray', linestyle='--', alpha=0.5)
    
    ax2 = axes[0, 1]
    x = np.arange(9)
    width = 0.35
    ax2.bar(x - width/2, result.goal_dist_a, width, label=result.team_a, color=colors[0], alpha=0.8)
    ax2.bar(x + width/2, result.goal_dist_b, width, label=result.team_b, color=colors[1], alpha=0.8)
    ax2.set_xlabel("Goals Scored")
    ax2.set_ylabel("Probability (%)")
    ax2.set_title("Goal Distribution", fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['0', '1', '2', '3', '4', '5', '6', '7', '8+'])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    ax3 = axes[1, 0]
    margins = sorted(result.margin_dist.keys())
    margin_pcts = [result.margin_dist[m] for m in margins]
    bar_colors = ['#39ff14' if m > 0 else '#00d4ff' if m < 0 else '#ffd700' for m in margins]
    ax3.bar(margins, margin_pcts, color=bar_colors, edgecolor='white', linewidth=0.5)
    ax3.set_xlabel(f"Goal Difference (+ = {result.team_a} wins)")
    ax3.set_ylabel("Probability (%)")
    ax3.set_title("Goal Difference Distribution", fontweight='bold')
    ax3.axvline(x=0, color='#ffd700', linewidth=2, label='Draw → Penalties')
    ax3.grid(axis='y', alpha=0.3)
    
    ax4 = axes[1, 1]
    im = ax4.imshow(result.score_matrix, cmap='YlGn', aspect='auto')
    ax4.set_xlabel(f"{result.team_b} Goals")
    ax4.set_ylabel(f"{result.team_a} Goals")
    ax4.set_title("Score Probability Matrix (%)", fontweight='bold')
    ax4.set_xticks(range(7))
    ax4.set_yticks(range(7))
    ax4.set_xticklabels(['0', '1', '2', '3', '4', '5', '6+'])
    ax4.set_yticklabels(['0', '1', '2', '3', '4', '5', '6+'])
    
    for i in range(7):
        for j in range(7):
            val = result.score_matrix[i, j]
            color = 'white' if val > result.score_matrix.max() / 2 else 'black'
            ax4.text(j, i, f"{val:.1f}", ha='center', va='center', color=color, fontsize=8)
            
    plt.colorbar(im, ax=ax4, label='Probability (%)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"\n   📊 Plot saved to: {save_path}")
    plt.show()

def export_results(result: SimulationResult, metrics: Dict[str, TeamMetrics], prefix: str = "wc2026_simulation"):
    results_df = pd.DataFrame([{
        "Match": f"{result.team_a} vs {result.team_b}",
        "Team_A": result.team_a,
        "Team_B": result.team_b,
        "Team_A_xG": result.team_a_xG,
        "Team_B_xG": result.team_b_xG,
        "Team_A_AvgGoals": result.team_a_avg_goals,
        "Team_B_AvgGoals": result.team_b_avg_goals,
        "Team_A_Wins": result.team_a_wins,
        "Team_B_Wins": result.team_b_wins,
        "Team_A_Win%": result.team_a_win_pct,
        "Team_B_Win%": result.team_b_win_pct,
        "Pens%": result.pens_pct,
        "Predicted_Champion": result.predicted_champion,
        "N_Simulations": result.n_simulations,
        "Seed": result.seed
    }])
    results_csv = f"{prefix}_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"   📄 Results saved to: {results_csv}")
    
    metrics_df = pd.DataFrame([{
        "Team": m.name,
        "GF": m.GF,
        "GA": m.GA,
        "MP": m.MP,
        "GF_pg": round(m.GF_pg, 4),
        "GA_pg": round(m.GA_pg, 4),
        "AttackStrength": round(m.AttackStrength, 4),
        "DefenceWeakness": round(m.DefenceWeakness, 4)
    } for m in metrics.values()])
    metrics_csv = f"{prefix}_team_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    print(f"   📄 Team metrics saved to: {metrics_csv}")
    
    json_data = {
        "metadata": {
            "simulation_date": datetime.now().isoformat(),
            "n_simulations": result.n_simulations,
            "seed": result.seed,
            "base_lambda": BASE_LAMBDA,
            "defence_floor": DEFENCE_FLOOR
        },
        "teams": {
            result.team_a: {
                "xG": result.team_a_xG,
                "avg_goals": result.team_a_avg_goals,
                "wins": result.team_a_wins,
                "win_pct": result.team_a_win_pct,
                "goal_distribution": result.goal_dist_a,
                "metrics": {
                    "GF": metrics[result.team_a].GF,
                    "GA": metrics[result.team_a].GA,
                    "MP": metrics[result.team_a].MP,
                    "attack_strength": round(metrics[result.team_a].AttackStrength, 4),
                    "defence_weakness": round(metrics[result.team_a].DefenceWeakness, 4)
                }
            },
            result.team_b: {
                "xG": result.team_b_xG,
                "avg_goals": result.team_b_avg_goals,
                "wins": result.team_b_wins,
                "win_pct": result.team_b_win_pct,
                "goal_distribution": result.goal_dist_b,
                "metrics": {
                    "GF": metrics[result.team_b].GF,
                    "GA": metrics[result.team_b].GA,
                    "MP": metrics[result.team_b].MP,
                    "attack_strength": round(metrics[result.team_b].AttackStrength, 4),
                    "defence_weakness": round(metrics[result.team_b].DefenceWeakness, 4)
                }
            }
        },
        "match": {
            "penalties_pct": result.pens_pct,
            "predicted_champion": result.predicted_champion,
            "margin_distribution": result.margin_dist,
            "score_matrix": result.score_matrix.tolist()
        },
        "sample_matches": [
            {
                "goals_a": m.goals_a,
                "goals_b": m.goals_b,
                "winner": m.winner,
                "penalties": m.went_to_pens
            } for m in result.sample_matches
        ]
    }
    json_file = f"{prefix}_full_results.json"
    with open(json_file, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"   📄 Full JSON saved to: {json_file}")

def main():
    parser = argparse.ArgumentParser(
        description="FIFA World Cup 2026 Final Monte Carlo Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--simulations", "-n", type=int, default=DEFAULT_N_SIMULATIONS)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--export", "-e", action="store_true")
    parser.add_argument("--save-plot", type=str, default=None)
    args = parser.parse_args()
    
    print("\n" + "═" * 70)
    print("   ⚽ FIFA WORLD CUP 2026 FINAL SIMULATOR ⚽")
    print("═" * 70)
    print(f"\n   Initializing simulation...")
    
    simulator = WorldCupSimulator(TEAMS_DATA, seed=args.seed)
    
    print("\n   📊 TEAM STRENGTH METRICS:")
    print("   " + "-" * 50)
    for name, m in simulator.metrics.items():
        flag = TEAMS_DATA[name].get("flag", "")
        print(f"   {flag} {name}:")
        print(f"      GF/Game: {m.GF_pg:.2f}  |  GA/Game: {m.GA_pg:.2f}")
        print(f"      Attack: {m.AttackStrength:.3f}  |  Defence: {m.DefenceWeakness:.3f}")
        
    print(f"\n   🎲 Running {args.simulations:,} simulations...")
    team_a, team_b = FINAL_MATCHUP
    result = simulator.simulate_final(team_a, team_b, args.simulations)
    
    print_results(result, TEAMS_DATA)
    if args.export:
        export_results(result, simulator.metrics)
    if not args.no_plot:
        plot_results(result, TEAMS_DATA, save_path=args.save_plot)
    return result

if __name__ == "__main__":
    main()