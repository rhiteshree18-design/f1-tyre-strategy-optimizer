import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title= "F1 Tire Strategy Optimizer",
    page_icon= "🏎️",
    layout= "wide"
)

#Title

st.title("🏎️ F1 Tire Strategy Optimization")

strategies = {
    0: {
        "name" : "Soft -> Medium",
        "true_reward":0.62
    },
    1: {
        "name": "Medium → Hard",
        "true_reward": 0.71
    },
     2: {
        "name": "Hard → Soft",
        "true_reward": 0.67
    },
    3: {
        "name": "Soft → Hard",
        "true_reward": 0.74
    },
    4: {
        "name": "Soft → Medium → Hard",
        "true_reward": 0.79
    },
    5: {
        "name": "Medium → Hard → Soft",
        "true_reward": 0.82
    },
    6: {
        "name": "Soft → Soft → Medium",
        "true_reward": 0.58
    },
    7: {
        "name": "Hard → Medium → Soft",
        "true_reward": 0.77
    }
}

st.subheader("Available Tire Strategies")

strategy_df = pd.DataFrame([
    {
        "Arm": arm,
        "Strategy": strategies[arm]["name"],
        "Success Probability" : strategies[arm]["true_reward"]

    }
    for arm in strategies
    
    
])

# print(strategy_df)


st.dataframe(strategy_df, use_container_width=True)

st.sidebar.header("Simulation Controls")

num_races = st.sidebar.slider(
    "Number of Stimulated Races",
    min_value=100,
    max_value=5000,
    value=1000,
    step=100
)

epsilon = st.sidebar.slider(
    "Exploration Rate (ε)",
    min_value=0.01,
    max_value=0.50,
    value= 0.1,
    step = 0.01
)

n_arms = len(strategies)

counts = np.zeros(n_arms)  #counter for number of times arms used

values = np.zeros(n_arms)

rewards_history = []
selected_arms = []

def pull_arm(arm):
    true_reward = strategies[arm]["true_reward"]
    reward = np.random.binomial(1, true_reward)
    return reward

def epsilon_greedy_func():
    #exploration
    if random.random() < epsilon:
        return random.randint(0, n_arms - 1)
    
    #exploitation
    return np.argmax(values)

for race in range(num_races):

    arm = epsilon_greedy_func()
    reward = pull_arm(arm)
    counts[arm] += 1
    values[arm] += (
        reward - values[arm]
    ) / counts[arm]  #Qnew = Qold + 1/N ( R - Qold)

    rewards_history.append(reward)
    selected_arms.append(arm)

st.subheader("Simulation Results")

results_df = pd.DataFrame({
    "Arm": list(strategies.keys()),
    "Strategy": [strategies[i]["name"]for i in strategies],
    "Selections": counts.astype(int),
    "Estimated Reward": np.round(values, 3),
    "True Reward" : [
        strategies[i]["true_reward"]
        for i in strategies
        ]
    })

st.dataframe(results_df, use_container_width=True)

best_arm = np.argmax(values)

st.success(
    f"""
🏆 Best Learned Strategy:
{strategies[best_arm]['name']}

Estimated Reward:
{values[best_arm]:.3f}
"""
)

# st.subheader("📈 Cumulative Reward Over Time")

# cumulative_rewards = np.cumsum(rewards_history)

# fig1, ax1 = plt.subplots(figsize=(10, 5))

# ax1.plot(cumulative_rewards)

# ax1.set_xlabel("Race Number")
# ax1.set_ylabel("Cumulative Reward")
# ax1.set_title("Learning Performance")

# st.pyplot(fig1)

# st.subheader("🎯 Strategy Selection Frequency")

# fig2, ax2 = plt.subplots(figsize=(10, 5))

# strategy_names = [
#     strategies[i]["name"]
#     for i in strategies
# ]

# ax2.bar(strategy_names, counts)

# ax2.set_xlabel("Tire Strategy")
# ax2.set_ylabel("Selections")
# ax2.set_title("Strategy Usage Frequency")

# plt.xticks(rotation=20)

# st.pyplot(fig2)
# st.subheader("🧠 Estimated Reward Learning")

# fig3, ax3 = plt.subplots(figsize=(10, 5))

# ax3.bar(
#     strategy_names,
#     values
# )

# ax3.set_xlabel("Strategy")
# ax3.set_ylabel("Estimated Reward")
# ax3.set_title("Learned Strategy Values")

# plt.xticks(rotation=20)

# st.pyplot(fig3)


# st.markdown("---")

st.caption(
    "F1 Tire Strategy Optimization using Epsilon-Greedy Multi-Armed Bandits"
)