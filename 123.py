def calculate_average_metrics(log_file_path):
    with open(log_file_path, 'r') as file:
        content = file.read()
    
    # Split each test case
    test_cases = content.split("--- Advanced Metrics ---")[1:]
    
    # Initialize statistics variables
    total_cases = len(test_cases)
    smoothness_sum = 0
    path_efficiency_sum = 0
    energy_consumption_sum = 0
    food_drops_sum = 0
    food_hits_human_sum = 0
    completion_time_sum = 0
    
    # Iterate through each test case and extract data
    for case in test_cases:
        lines = case.strip().split('\n')
        
        # Extract advanced metrics
        for line in lines:
            if "Smoothness (higher is better):" in line:
                smoothness_sum += float(line.split(': ')[1])
            elif "Path efficiency:" in line:
                path_efficiency_sum += float(line.split(': ')[1])
            elif "Energy consumption:" in line:
                energy_consumption_sum += float(line.split(': ')[1])
            elif "Food drops:" in line:
                food_drops_sum += int(line.split(': ')[1])
            elif "Food hits human:" in line:
                food_hits_human_sum += int(line.split(': ')[1])
            elif "Task completion time:" in line:
                time_str = line.split(': ')[1].replace(' seconds', '')
                completion_time_sum += float(time_str)
    
    # Calculate averages
    avg_smoothness = smoothness_sum / total_cases
    avg_path_efficiency = path_efficiency_sum / total_cases
    avg_energy_consumption = energy_consumption_sum / total_cases
    avg_food_drops = food_drops_sum / total_cases
    avg_food_hits_human = food_hits_human_sum / total_cases
    avg_completion_time = completion_time_sum / total_cases
    
    # Print results
    print(f"Advanced Metrics Averages (based on {total_cases} samples):")
    print(f"Average Smoothness: {avg_smoothness:.4f}")
    print(f"Average Path Efficiency: {avg_path_efficiency:.4f}")
    print(f"Average Energy Consumption: {avg_energy_consumption:.4f}")
    print(f"Average Food Drops: {avg_food_drops:.2f}")
    print(f"Average Food Hits Human: {avg_food_hits_human:.2f}")
    print(f"Average Completion Time: {avg_completion_time:.2f} seconds")

# Usage example
calculate_average_metrics("trained_models10w.txt")


