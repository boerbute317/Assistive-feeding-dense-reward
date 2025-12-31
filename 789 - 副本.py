import matplotlib.pyplot as plt
import numpy as np

# Training iterations
iterations = [20000, 100000]
x_labels = ["20K", "100K"]
x = np.arange(len(x_labels))

# Dense reward model data
dense_reward_mean = [583.01, 786.61]
dense_reward_std = [83.16, 94.29]
dense_force_mean = [0.17, 0.38]
dense_force_std = [0.12, 0.19]
dense_task_success_mean = [0.02, 0.22]
dense_task_success_std = [0.14, 0.41]
dense_smoothness = [0.0094, 0.0095]
dense_path_efficiency = [0.2498, 0.2597]
dense_energy_consumption = [0.3930, 0.3918]
dense_food_drops = [0.72, 0.39]
dense_food_hits_human = [0.35, 0.28]
dense_completion_time = [2.33, 2.12]

# Sparse reward model data
sparse_reward_mean = [-3.73, -6.64]
sparse_reward_std = [41.66, 30.94]
sparse_force_mean = [0.34, 0.08]
sparse_force_std = [0.21, 0.12]
sparse_task_success_mean = [0.06, 0.04]
sparse_task_success_std = [0.24, 0.20]
sparse_smoothness = [0.0090, 0.0093]
sparse_path_efficiency = [0.2405, 0.2488]
sparse_energy_consumption = [0.3910, 0.3886]
sparse_food_drops = [0.28, 0.20]
sparse_food_hits_human = [0.35, 0.16]
sparse_completion_time = [2.25, 2.39]

# Create figure with subplots for comparing both models
plt.figure(figsize=(18, 15))

# 1. Average Reward
plt.subplot(3, 2, 1)
plt.errorbar(x - 0.1, dense_reward_mean, yerr=dense_reward_std, fmt='o-', capsize=5, color='blue', label='Dense Reward Model')
plt.errorbar(x + 0.1, sparse_reward_mean, yerr=sparse_reward_std, fmt='o-', capsize=5, color='red', label='Sparse Reward Model')
plt.xticks(x, x_labels)
plt.title('Average Reward with Standard Deviation')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 2. Task Success Rate
plt.subplot(3, 2, 2)
plt.errorbar(x - 0.1, dense_task_success_mean, yerr=dense_task_success_std, fmt='o-', capsize=5, color='blue', label='Dense Reward Model')
plt.errorbar(x + 0.1, sparse_task_success_mean, yerr=sparse_task_success_std, fmt='o-', capsize=5, color='red', label='Sparse Reward Model')
plt.xticks(x, x_labels)
plt.title('Task Success Rate with Standard Deviation')
plt.xlabel('Training Iterations')
plt.ylabel('Success Rate')
plt.legend()
plt.grid(True)

# 3. Average Force
plt.subplot(3, 2, 3)
plt.errorbar(x - 0.1, dense_force_mean, yerr=dense_force_std, fmt='o-', capsize=5, color='blue', label='Dense Reward Model')
plt.errorbar(x + 0.1, sparse_force_mean, yerr=sparse_force_std, fmt='o-', capsize=5, color='red', label='Sparse Reward Model')
plt.xticks(x, x_labels)
plt.title('Average Force with Standard Deviation')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 4. Trajectory Smoothness
plt.subplot(3, 2, 4)
plt.plot(x - 0.1, dense_smoothness, 'o-', color='blue', label='Dense Reward Model')
plt.plot(x + 0.1, sparse_smoothness, 'o-', color='red', label='Sparse Reward Model')
plt.xticks(x, x_labels)
plt.title('Trajectory Smoothness')
plt.xlabel('Training Iterations')
plt.ylabel('Value (higher is better)')
plt.legend()
plt.grid(True)

# 5. Food Handling Issues
plt.subplot(3, 2, 5)
width = 0.2
plt.bar(x - 0.2, dense_food_drops, width=width, color='skyblue', label='Dense Model Food Drops')
plt.bar(x, dense_food_hits_human, width=width, color='royalblue', label='Dense Model Food Hits Human')
plt.bar(x + 0.2, sparse_food_drops, width=width, color='lightcoral', label='Sparse Model Food Drops')
plt.bar(x + 0.4, sparse_food_hits_human, width=width, color='firebrick', label='Sparse Model Food Hits Human')
plt.xticks(x, x_labels)
plt.title('Food Handling Issues')
plt.xlabel('Training Iterations')
plt.ylabel('Average Occurrences')
plt.legend()
plt.grid(True)

# 6. Efficiency Metrics
plt.subplot(3, 2, 6)
# Path Efficiency
plt.plot(x - 0.15, dense_path_efficiency, 'o-', color='blue', label='Dense Model Path Efficiency')
plt.plot(x + 0.15, sparse_path_efficiency, 'o-', color='red', label='Sparse Model Path Efficiency')
# Energy Consumption
plt.plot(x - 0.15, dense_energy_consumption, 'D-', color='darkblue', label='Dense Model Energy Consumption')
plt.plot(x + 0.15, sparse_energy_consumption, 'D-', color='darkred', label='Sparse Model Energy Consumption')
# Completion Time
plt.plot(x - 0.15, dense_completion_time, 's-', color='lightblue', label='Dense Model Completion Time')
plt.plot(x + 0.15, sparse_completion_time, 's-', color='lightcoral', label='Sparse Model Completion Time')
plt.xticks(x, x_labels)
plt.title('Efficiency Metrics')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)

plt.tight_layout()
plt.savefig('dense_vs_sparse_reward_models_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Additional visualization with alternative layout for efficiency metrics
plt.figure(figsize=(18, 18))

# 1-3: Same as before
# 1. Average Reward
plt.subplot(3, 3, 1)
plt.errorbar(x - 0.1, dense_reward_mean, yerr=dense_reward_std, fmt='o-', capsize=5, color='blue', label='Dense')
plt.errorbar(x + 0.1, sparse_reward_mean, yerr=sparse_reward_std, fmt='o-', capsize=5, color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Average Reward')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 2. Task Success Rate
plt.subplot(3, 3, 2)
plt.errorbar(x - 0.1, dense_task_success_mean, yerr=dense_task_success_std, fmt='o-', capsize=5, color='blue', label='Dense')
plt.errorbar(x + 0.1, sparse_task_success_mean, yerr=sparse_task_success_std, fmt='o-', capsize=5, color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Task Success Rate')
plt.xlabel('Training Iterations')
plt.ylabel('Success Rate')
plt.legend()
plt.grid(True)

# 3. Average Force
plt.subplot(3, 3, 3)
plt.errorbar(x - 0.1, dense_force_mean, yerr=dense_force_std, fmt='o-', capsize=5, color='blue', label='Dense')
plt.errorbar(x + 0.1, sparse_force_mean, yerr=sparse_force_std, fmt='o-', capsize=5, color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Average Force')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 4. Trajectory Smoothness
plt.subplot(3, 3, 4)
plt.plot(x - 0.1, dense_smoothness, 'o-', color='blue', label='Dense')
plt.plot(x + 0.1, sparse_smoothness, 'o-', color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Trajectory Smoothness')
plt.xlabel('Training Iterations')
plt.ylabel('Value (higher is better)')
plt.legend()
plt.grid(True)

# 5. Path Efficiency
plt.subplot(3, 3, 5)
plt.plot(x - 0.1, dense_path_efficiency, 'o-', color='blue', label='Dense')
plt.plot(x + 0.1, sparse_path_efficiency, 'o-', color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Path Efficiency')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 6. Energy Consumption
plt.subplot(3, 3, 6)
plt.plot(x - 0.1, dense_energy_consumption, 'o-', color='blue', label='Dense')
plt.plot(x + 0.1, sparse_energy_consumption, 'o-', color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Energy Consumption')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# 7. Food Drops
plt.subplot(3, 3, 7)
plt.bar(x - 0.1, dense_food_drops, width=0.2, color='blue', label='Dense')
plt.bar(x + 0.1, sparse_food_drops, width=0.2, color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Food Drops')
plt.xlabel('Training Iterations')
plt.ylabel('Average Occurrences')
plt.legend()
plt.grid(True)

# 8. Food Hits Human
plt.subplot(3, 3, 8)
plt.bar(x - 0.1, dense_food_hits_human, width=0.2, color='blue', label='Dense')
plt.bar(x + 0.1, sparse_food_hits_human, width=0.2, color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Food Hits Human')
plt.xlabel('Training Iterations')
plt.ylabel('Average Occurrences')
plt.legend()
plt.grid(True)

# 9. Completion Time
plt.subplot(3, 3, 9)
plt.plot(x - 0.1, dense_completion_time, 'o-', color='blue', label='Dense')
plt.plot(x + 0.1, sparse_completion_time, 'o-', color='red', label='Sparse')
plt.xticks(x, x_labels)
plt.title('Completion Time')
plt.xlabel('Training Iterations')
plt.ylabel('Seconds')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('dense_vs_sparse_detailed_metrics.png', dpi=300, bbox_inches='tight')
plt.show()


