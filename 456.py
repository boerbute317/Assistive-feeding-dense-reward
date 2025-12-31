import matplotlib.pyplot as plt
import numpy as np

# Data from the model logs
training_iterations = [20000, 100000]  # 2w and 10w iterations

# Performance metrics
reward_mean = [583.01, 786.61]
reward_std = [83.16, 94.29]
force_mean = [0.17, 0.38]
force_std = [0.12, 0.19]
task_success_mean = [0.02, 0.22]
task_success_std = [0.14, 0.41]

# Advanced metrics
smoothness = [0.0094, 0.0095]
path_efficiency = [0.2498, 0.2597]
energy_consumption = [0.3930, 0.3918]
food_drops = [0.72, 0.39]
food_hits_human = [0.35, 0.28]
completion_time = [2.33, 2.12]

# Create a figure with subplots
plt.figure(figsize=(15, 12))

# Define x-axis labels
x_labels = ["20K", "100K"]
x = np.arange(len(x_labels))

# Plot each metric
plt.subplot(3, 2, 1)
plt.plot(x, reward_mean, 'o-', label='Reward Mean')
plt.xticks(x, x_labels)
plt.title('Average Reward')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.grid(True)

plt.subplot(3, 2, 2)
plt.plot(x, task_success_mean, 'o-', color='green', label='Task Success Rate')
plt.xticks(x, x_labels)
plt.title('Task Success Rate')
plt.xlabel('Training Iterations')
plt.ylabel('Success Rate')
plt.grid(True)

plt.subplot(3, 2, 3)
plt.plot(x, force_mean, 'o-', color='red', label='Force Mean')
plt.xticks(x, x_labels)
plt.title('Average Force')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.grid(True)

plt.subplot(3, 2, 4)
plt.plot(x, smoothness, 'o-', color='purple', label='Smoothness')
plt.xticks(x, x_labels)
plt.title('Trajectory Smoothness')
plt.xlabel('Training Iterations')
plt.ylabel('Value (higher is better)')
plt.grid(True)

plt.subplot(3, 2, 5)
plt.plot(x, food_drops, 'o-', color='orange', label='Food Drops')
plt.plot(x, food_hits_human, 'o-', color='brown', label='Food Hits Human')
plt.xticks(x, x_labels)
plt.title('Food Handling Issues')
plt.xlabel('Training Iterations')
plt.ylabel('Average Occurrences')
plt.legend()
plt.grid(True)

plt.subplot(3, 2, 6)
plt.plot(x, path_efficiency, 'o-', color='blue', label='Path Efficiency')
plt.plot(x, energy_consumption, 'o-', color='green', label='Energy Consumption')
plt.plot(x, completion_time, 'o-', color='red', label='Completion Time')
plt.xticks(x, x_labels)
plt.title('Efficiency Metrics')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_performance_metrics.png')
plt.show()

# Create a more detailed version with error bars where available
plt.figure(figsize=(15, 12))

plt.subplot(3, 2, 1)
plt.errorbar(x, reward_mean, yerr=reward_std, fmt='o-', capsize=5, label='Reward Mean')
plt.xticks(x, x_labels)
plt.title('Average Reward with Standard Deviation')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.grid(True)

plt.subplot(3, 2, 2)
plt.errorbar(x, task_success_mean, yerr=task_success_std, fmt='o-', capsize=5, color='green', label='Task Success Rate')
plt.xticks(x, x_labels)
plt.title('Task Success Rate with Standard Deviation')
plt.xlabel('Training Iterations')
plt.ylabel('Success Rate')
plt.grid(True)

plt.subplot(3, 2, 3)
plt.errorbar(x, force_mean, yerr=force_std, fmt='o-', capsize=5, color='red', label='Force Mean')
plt.xticks(x, x_labels)
plt.title('Average Force with Standard Deviation')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.grid(True)

plt.subplot(3, 2, 4)
plt.plot(x, smoothness, 'o-', color='purple', label='Smoothness')
plt.xticks(x, x_labels)
plt.title('Trajectory Smoothness')
plt.xlabel('Training Iterations')
plt.ylabel('Value (higher is better)')
plt.grid(True)

plt.subplot(3, 2, 5)
plt.plot(x, food_drops, 'o-', color='orange', label='Food Drops')
plt.plot(x, food_hits_human, 'o-', color='brown', label='Food Hits Human')
plt.xticks(x, x_labels)
plt.title('Food Handling Issues')
plt.xlabel('Training Iterations')
plt.ylabel('Average Occurrences')
plt.legend()
plt.grid(True)

plt.subplot(3, 2, 6)
plt.plot(x, path_efficiency, 'o-', color='blue', label='Path Efficiency')
plt.plot(x, energy_consumption, 'o-', color='green', label='Energy Consumption')
plt.plot(x, completion_time, 'o-', color='red', label='Completion Time')
plt.xticks(x, x_labels)
plt.title('Efficiency Metrics')
plt.xlabel('Training Iterations')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_performance_metrics_with_std.png')
plt.show()

# Function to create a more general visualization tool
def visualize_metrics(log_files, iterations, output_filename="model_comparison.png"):
    """
    Create visualizations of model performance metrics across different training iterations.
    
    Args:
        log_files (list): List of log file paths
        iterations (list): List of corresponding training iterations
        output_filename (str): Name of the output file
    """
    # Initialize data storage
    data = {
        "iterations": iterations,
        "reward_mean": [],
        "reward_std": [],
        "force_mean": [],
        "force_std": [],
        "task_success_mean": [],
        "task_success_std": [],
        "smoothness": [],
        "path_efficiency": [],
        "energy_consumption": [],
        "food_drops": [],
        "food_hits_human": [],
        "completion_time": []
    }
    
    # Extract data from each log file
    for log_file in log_files:
        with open(log_file, 'r') as file:
            content = file.read()
        
        # Extract basic metrics
        lines = content.strip().split('\n')
        for i, line in enumerate(lines):
            if "Reward Mean:" in line:
                data["reward_mean"].append(float(line.split(': ')[1]))
            elif "Reward Std:" in line:
                data["reward_std"].append(float(line.split(': ')[1]))
            elif "Force Mean:" in line:
                data["force_mean"].append(float(line.split(': ')[1]))
            elif "Force Std:" in line:
                data["force_std"].append(float(line.split(': ')[1]))
            elif "Task Success Mean:" in line:
                data["task_success_mean"].append(float(line.split(': ')[1]))
            elif "Task Success Std:" in line:
                data["task_success_std"].append(float(line.split(': ')[1]))
            elif "Average Smoothness:" in line:
                data["smoothness"].append(float(line.split(': ')[1]))
            elif "Average Path Efficiency:" in line:
                data["path_efficiency"].append(float(line.split(': ')[1]))
            elif "Average Energy Consumption:" in line:
                data["energy_consumption"].append(float(line.split(': ')[1]))
            elif "Average Food Drops:" in line:
                data["food_drops"].append(float(line.split(': ')[1]))
            elif "Average Food Hits Human:" in line:
                data["food_hits_human"].append(float(line.split(': ')[1]))
            elif "Average Completion Time:" in line:
                data["completion_time"].append(float(line.split(': ')[1].replace(' seconds', '')))
    
    # Create the visualizations similar to above
    plt.figure(figsize=(15, 12))
    x_labels = [f"{it//1000}K" for it in iterations]
    x = np.arange(len(x_labels))
    
    # Plot the metrics
    # (similar to above plotting code)
    
    plt.tight_layout()
    plt.savefig(output_filename)
    plt.show()

# Example usage of the function
# visualize_metrics(
#     ["trained_models_dense_reward-new2w.txt", "trained_models_dense_reward-new10w.txt"],
#     [20000, 100000],
#     "dense_reward_model_comparison.png"
# )


