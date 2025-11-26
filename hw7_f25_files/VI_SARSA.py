import sys, time, argparse
import gym
import numpy as np
from tqdm import tqdm
from lib.common_utils import TabularUtils
from lib.regEnvs import *



class Tabular_DP:
    def __init__(self, args):
        self.env = args.env # 
        self.gamma = 0.99 # discount factor
        self.theta = 1e-5 # convergence threshold
        self.max_iterations = 1000
        self.nA = self.env.action_space.n # 4
        self.nS = self.env.observation_space.n # 16 or 64

    def compute_q_value_cur_state(self, s, value_func):
        """ Helper function to calculate Q(s, a) for all actions 'a' in a single state 's'.
        Formula: Q(s,a) = sum_{s', r} P(s', r | s, a) * [r + gamma * V(s')]
        """
        q_s = np.zeros(self.nA)
        # iterate
        for a in range(self.nA):
            #transition dynamics
            for prob, next_state, reward, done in self.env.P[s][a]:
                #Bellman update term for this transition
                
                future_val = 0 if done else value_func[next_state]
                q_s[a] += prob * (reward + self.gamma * future_val)
        return q_s

    def value_iteration(self):
        """
          Algorithm 2: Value Iteration
        1. Iteratively update V(s) using the Bellman Optimality Equation.
        2. Once converged, derive the optimal policy by acting greedily w.r.t V(s).
        """
        value_func = np.zeros(self.nS)
        policy_optimal = np.zeros([self.nS, self.nA])

        for i in range(self.max_iterations):
            delta = 0
            for s in range(self.nS):
                v_old = value_func[s]
                q_values = self.compute_q_value_cur_state(s, value_func)

                # update V(s)
                value_func[s] = np.max(q_values)

                #update delta
                delta = max(delta, np.abs(v_old - value_func[s]))

            # check for convergence (moved outside state loop)
            if delta < self.theta:
                print(f"Value Iteration converged at iteration {i+1}")
                break
        
        # policy extraction
        for s in range(self.nS):
            q_values = self.compute_q_value_cur_state(s, value_func)
            #best action
            best_action = np.argmax(q_values)
            # create one-hot encoding for the policy
            policy_optimal[s,best_action] = 1.0

        return value_func, policy_optimal


class Tabular_TD:
    def __init__(self, args, epsilon=0.2):
        self.env = args.env
        self.num_episodes = 10000
        self.gamma = 0.99
        self.alpha = 0.05 # Learning rate
        self.epsilon = epsilon  # Store epsilon as instance variable
        self.env_nA = self.env.action_space.n
        self.env_nS = self.env.observation_space.n
        self.tabularUtils = TabularUtils(self.env)
    
    def sarsa(self):
        """
        Algorithm 3: SARSA (On-Policy TD Learning)
        Q(S, A) <- Q(S, A) + alpha * [R + gamma * Q(S', A') - Q(S, A)]
        """
        # Initialize Q-table with zeros
        Q = np.zeros((self.env_nS, self.env_nA))
        
        # Loop over episodes
        for i in tqdm(range(self.num_episodes), desc=f"SARSA Training (ε={self.epsilon})"):
            # Initialize state S
            s = self.env.reset()
            a = self.tabularUtils.epsilon_greedy_policy(Q[s], self.epsilon)
            
            done = False
            while not done:
                # Take action A, observe R, S'
                s_next, reward, done, _ = self.env.step(a)
                a_next = self.tabularUtils.epsilon_greedy_policy(Q[s_next], self.epsilon)
                
                # Compute TD Target
                # If terminal, value of next state is 0
                q_next_val = 0 if done else Q[s_next][a_next]
                td_target = reward + self.gamma * q_next_val
                
                # Update Q(S, A)
                Q[s][a] += self.alpha * (td_target - Q[s][a])
                
                # Move to next state
                s = s_next
                a = a_next

        sarsa_policy = np.zeros((self.env_nS, self.env_nA))
        for s in range(self.env_nS):
            best_action = np.argmax(Q[s])
            sarsa_policy[s, best_action] = 1.0

        return Q, sarsa_policy


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map_size', dest='map_size', type=int, default=4,
                        choices=[4, 8], help="Specify the map size: 4 or 8.")
    parser.add_argument('--epsilon', dest='epsilon', type=float, default=0.2,
                        help="Epsilon for epsilon-greedy policy in SARSA (default: 0.2)")
    parser.add_argument('--report', dest='report_mode', action='store_true',
                        help="Generate detailed Results")
    return parser.parse_args()


def print_value_function(V, map_size, title="Value Function"):
    """Print value function as a grid"""
    V_grid = V.reshape(map_size, map_size)
    print(f"\n{title}:")
    print(np.array2string(V_grid, precision=4, suppress_small=True, 
                         formatter={'float_kind':lambda x: f"{x:7.4f}"}))
    

def print_policy_grid(policy_onehot, map_size, tabularUtils, title="Policy"):
    """Print policy as arrows and action indices"""
    policy_det = tabularUtils.onehot_policy_to_deterministic_policy(policy_onehot)
    policy_grid = policy_det.reshape(map_size, map_size).astype(int)
    arrows = ['left', 'down', 'right', 'up']
    
    print(f"\n{title} (Action Indices):")
    print(policy_grid)
    
    print(f"\n{title} (Arrows):")
    for row in policy_grid:
        print([arrows[a] for a in row])


def compare_policies(policy1, policy2, tabularUtils):
    """Compare two policies and compute agreement percentage"""
    policy1_det = tabularUtils.onehot_policy_to_deterministic_policy(policy1)
    policy2_det = tabularUtils.onehot_policy_to_deterministic_policy(policy2)
    agreement = np.sum(policy1_det == policy2_det) / len(policy1_det)
    return agreement * 100


def test_policy_success(env, policy, tabularUtils, num_trials=100):
    """Test how often a policy successfully reaches the goal"""
    successes = 0
    for _ in range(num_trials):
        s = env.reset()
        done = False
        steps = 0
        max_steps = 100  # Prevent infinite loops
        
        while not done and steps < max_steps:
            a = np.argmax(policy[s])
            s, reward, done, _ = env.step(a)
            steps += 1
            if reward > 0:  # Reached goal
                successes += 1
                break
    
    return successes / num_trials * 100


# __Main___

if __name__ == "__main__":
    args = parse_arguments()
    if args.map_size == 4:
        args.env_name = "FrozenLake-Deterministic-v1"
    elif args.map_size == 8:
        args.env_name = "FrozenLake-Deterministic-8x8-v1"
    
    # Initialize Environment
    args.env = gym.make(args.env_name)
    tabularUtils = TabularUtils(args.env)
    
    print("="*70)
    print(f"FrozenLake {args.map_size}x{args.map_size} - Reinforcement Learning")
    print("="*70)
    
    # ========== PART 4.2: VALUE ITERATION ==========
    print("\n" + "="*70)
    print("PART 4.2: VALUE ITERATION")
    print("="*70)
    
    dp = Tabular_DP(args)
    V_opt, policy_optimal = dp.value_iteration()
    
    if args.report_mode:
        print_value_function(V_opt, args.map_size, "Optimal Value Function V*(s)")
        print_policy_grid(policy_optimal, args.map_size, tabularUtils, "Optimal Policy π*(s)")
        
        # Test VI policy success rate
        vi_success = test_policy_success(args.env, policy_optimal, tabularUtils)
        print(f"\nValue Iteration Policy Success Rate: {vi_success:.1f}%")
    
    print("\nVisualizing Value Iteration Policy:")
    tabularUtils.render(policy_optimal)
    
    # ========== PART 4.3: SARSA ==========
    print("\n" + "="*70)
    print(f"PART 4.3: SARSA (epsilon={args.epsilon})")
    print("="*70)
    
    td = Tabular_TD(args, epsilon=args.epsilon)
    Q_sarsa, policy_sarsa = td.sarsa()
    
    if args.report_mode:
        print_policy_grid(policy_sarsa, args.map_size, tabularUtils, "SARSA Policy")
        
        # Compare policies
        agreement = compare_policies(policy_optimal, policy_sarsa, tabularUtils)
        print(f"\nPolicy Agreement (VI vs SARSA): {agreement:.1f}%")
        
        # Test SARSA policy success rate
        sarsa_success = test_policy_success(args.env, policy_sarsa, tabularUtils)
        print(f"SARSA Policy Success Rate: {sarsa_success:.1f}%")
        
        # Show Q-values for first few states (for understanding)
        print(f"\nSample Q-values (first 5 states):")
        print(Q_sarsa[:5])
    
    print("\nVisualizing SARSA Policy:")
    tabularUtils.render(policy_sarsa)
    
    # ========== SUMMARY ==========
    if args.report_mode:
        print("\n" + "="*70)
        print("SUMMARY FOR REPORT")
        print("="*70)
        print(f"\nEnvironment: FrozenLake {args.map_size}x{args.map_size} (Deterministic)")
        print(f"Epsilon: {args.epsilon}")
        print(f"\nKey Results:")
        print(f"  - VI Policy Success Rate: {vi_success:.1f}%")
        print(f"  - SARSA Policy Success Rate: {sarsa_success:.1f}%")
        print(f"  - Policy Agreement: {agreement:.1f}%")
        print(f"\nFor different epsilon values, run:")
        print(f"  python VI_SARSA.py --epsilon 0.01 --report")
        print(f"  python VI_SARSA.py --epsilon 0.2 --report")
        print("="*70)