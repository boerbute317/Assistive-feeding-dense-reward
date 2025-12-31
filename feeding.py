import numpy as np
import pybullet as p
import time  # 添加时间模块用于记录任务完成时间

from .env import AssistiveEnv
from .agents import furniture
from .agents.furniture import Furniture

class FeedingEnv(AssistiveEnv):
    def __init__(self, robot, human):
        super(FeedingEnv, self).__init__(robot=robot, human=human, task='feeding', obs_robot_len=(18 + len(robot.controllable_joint_indices) - (len(robot.wheel_joint_indices) if robot.mobile else 0)), obs_human_len=(19 + len(human.controllable_joint_indices)))
        # 记录最小的勺子到嘴的距离（仅用于评估）
        self.min_spoon_mouth_distance = float('inf')
        
        # 添加用于评估的指标跟踪变量
        self.trajectory_points = []  # 记录轨迹点
        self.start_time = None       # 任务开始时间
        self.food_drop_count = 0     # 食物掉落次数
        self.food_hit_human_count = 0  # 食物撞到人体次数
        self.total_energy = 0.0      # 累计能源消耗
        self.prev_joint_angles = None  # 上一步的关节角度
        self.direct_distance = None  # 起点到终点的直线距离
        self.actual_distance = 0.0   # 实际移动距离
        self.step_count = 0          # 记录步数

    def step(self, action):
        if self.human.controllable:
            action = np.concatenate([action['robot'], action['human']])
        
        # 记录上一步的关节角度用于计算能源消耗
        if self.prev_joint_angles is None:
            self.prev_joint_angles = np.array(self.robot.get_joint_angles(self.robot.controllable_joint_indices))
        
        # 记录轨迹点（执行动作前）
        spoon_pos_before, _ = self.tool.get_base_pos_orient()
        self.trajectory_points.append(np.array(spoon_pos_before))
        
        self.take_step(action)
        self.step_count += 1
        
        # 计算能源消耗（简化模型：关节角度变化的平方和）
        current_joint_angles = np.array(self.robot.get_joint_angles(self.robot.controllable_joint_indices))
        joint_movement = np.abs(current_joint_angles - self.prev_joint_angles)
        energy_used = np.sum(joint_movement ** 2)  # 简化的能量消耗模型
        self.total_energy += energy_used
        self.prev_joint_angles = current_joint_angles
        
        # 计算轨迹距离
        if len(self.trajectory_points) >= 2:
            self.actual_distance += np.linalg.norm(
                np.array(self.trajectory_points[-1]) - np.array(self.trajectory_points[-2]))
        
        obs = self._get_obs()

        reward_food, food_mouth_velocities, food_hit_human_reward = self.get_food_rewards()

        # Get human preferences
        end_effector_velocity = np.linalg.norm(self.robot.get_velocity(self.robot.right_end_effector))
        preferences_score = self.human_preferences(end_effector_velocity=end_effector_velocity, total_force_on_human=self.total_force_on_human, tool_force_at_target=self.spoon_force_on_human, food_hit_human_reward=food_hit_human_reward, food_mouth_velocities=food_mouth_velocities)

        spoon_pos, spoon_orient = self.tool.get_base_pos_orient()
        spoon_pos = np.array(spoon_pos)

        # 计算勺子到嘴的距离（仅用于评估，不影响奖励）
        distance_to_mouth = np.linalg.norm(self.target_pos - spoon_pos)
        if distance_to_mouth < self.min_spoon_mouth_distance:
            self.min_spoon_mouth_distance = distance_to_mouth
        
        # 动作平滑度奖励：惩罚大幅度动作
        reward_action = -np.linalg.norm(action)
        
        # 稀疏奖励机制：只包含基本的食物奖励和基础动作惩罚
        reward = (self.config('action_weight') * reward_action + 
                 self.config('food_reward_weight') * reward_food + 
                 preferences_score)
        
        # 更新食物掉落次数
        if reward_food == -5:
            self.food_drop_count += 1
            
        # 更新食物撞击人体次数
        if food_hit_human_reward < 0:
            self.food_hit_human_count -= food_hit_human_reward  # 翻转负奖励为正计数

        if self.gui and (reward_food != 0):
            print('Task success:', self.task_success, 'Food reward:', reward_food)

        # 创建扩展信息字典，包含高级评估指标
        ext_info = {
            'food_drops': self.food_drop_count,
            'food_hits_human': self.food_hit_human_count,
            'energy_consumption': self.total_energy,
            'steps_taken': self.step_count
        }
        
        # 计算轨迹平滑度（使用加速度的均方根）
        if len(self.trajectory_points) >= 3:
            velocities = [self.trajectory_points[i+1] - self.trajectory_points[i] 
                         for i in range(len(self.trajectory_points)-1)]
            accelerations = [velocities[i+1] - velocities[i] 
                            for i in range(len(velocities)-1)]
            if accelerations:
                acc_magnitudes = [np.linalg.norm(acc) for acc in accelerations]
                ext_info['trajectory_smoothness'] = -np.sqrt(np.mean(np.array(acc_magnitudes)**2))  # 负值，越接近0越平滑
        
        # 计算路径效率（如果有起点和终点）
        if self.direct_distance is not None and self.actual_distance > 0:
            ext_info['path_efficiency'] = self.direct_distance / self.actual_distance  # 1.0是完美直线，越小越低效
            
        # 合并原有信息和扩展信息
        info = {'total_force_on_human': self.total_force_on_human, 
                'task_success': int(self.task_success >= self.total_food_count*self.config('task_success_threshold')), 
                'action_robot_len': self.action_robot_len, 
                'action_human_len': self.action_human_len, 
                'obs_robot_len': self.obs_robot_len, 
                'obs_human_len': self.obs_human_len}
        info.update(ext_info)
        
        done = self.iteration >= 200
        
        # 如果任务完成，记录任务时间
        if done:
            if self.start_time is not None:
                task_time = time.time() - self.start_time
                info['task_completion_time'] = task_time
            
            # 输出额外的评估指标 - 始终打印，不再受GUI状态限制
            print('\n--- Advanced Metrics ---')
            print(f'Food drops: {self.food_drop_count}')
            print(f'Food hits human: {self.food_hit_human_count}')
            if 'trajectory_smoothness' in ext_info:
                print(f'Smoothness (higher is better): {-ext_info["trajectory_smoothness"]:.4f}')
            if 'path_efficiency' in ext_info:
                print(f'Path efficiency: {ext_info["path_efficiency"]:.4f}')
            print(f'Energy consumption: {self.total_energy:.4f}')
            print(f'Steps taken: {self.step_count}')
            if 'task_completion_time' in info:
                print(f'Task completion time: {info["task_completion_time"]:.2f} seconds')
            print('------------------------\n')

        if not self.human.controllable:
            return obs, reward, done, info
        else:
            # Co-optimization with both human and robot controllable
            return obs, {'robot': reward, 'human': reward}, {'robot': done, 'human': done, '__all__': done}, {'robot': info, 'human': info}

    def get_total_force(self):
        robot_force_on_human = np.sum(self.robot.get_contact_points(self.human)[-1])
        spoon_force_on_human = np.sum(self.tool.get_contact_points(self.human)[-1])
        return robot_force_on_human, spoon_force_on_human

    def get_food_rewards(self):
        # Check all food particles to see if they have left the spoon or entered the person's mouth
        # Give the robot a reward or penalty depending on food particle status
        food_reward = 0
        food_hit_human_reward = 0
        food_mouth_velocities = []
        foods_to_remove = []
        foods_active_to_remove = []
        for f in self.foods:
            food_pos, food_orient = f.get_base_pos_orient()
            distance_to_mouth = np.linalg.norm(self.target_pos - food_pos)
            if distance_to_mouth < 0.03:
                # Food is close to the person's mouth. Delete particle and give robot a reward
                food_reward += 20
                self.task_success += 1
                food_velocity = np.linalg.norm(f.get_velocity(f.base))
                food_mouth_velocities.append(food_velocity)
                foods_to_remove.append(f)
                foods_active_to_remove.append(f)
                f.set_base_pos_orient(self.np_random.uniform(1000, 2000, size=3), [0, 0, 0, 1])
                continue
            elif len(f.get_closest_points(self.tool, distance=0.1)[-1]) == 0:
                # Delete particle and give robot a penalty for spilling food
                food_reward -= 5
                foods_to_remove.append(f)
                continue
        for f in self.foods_active:
            if len(f.get_contact_points(self.human)[-1]) > 0:
                # Record that this food particle just hit the person, so that we can penalize the robot
                food_hit_human_reward -= 1
                foods_active_to_remove.append(f)
        self.foods = [f for f in self.foods if f not in foods_to_remove]
        self.foods_active = [f for f in self.foods_active if f not in foods_active_to_remove]
        return food_reward, food_mouth_velocities, food_hit_human_reward

    def _get_obs(self, agent=None):
        spoon_pos, spoon_orient = self.tool.get_base_pos_orient()
        spoon_pos_real, spoon_orient_real = self.robot.convert_to_realworld(spoon_pos, spoon_orient)
        robot_joint_angles = self.robot.get_joint_angles(self.robot.controllable_joint_indices)
        # Fix joint angles to be in [-pi, pi]
        robot_joint_angles = (np.array(robot_joint_angles) + np.pi) % (2*np.pi) - np.pi
        if self.robot.mobile:
            # Don't include joint angles for the wheels
            robot_joint_angles = robot_joint_angles[len(self.robot.wheel_joint_indices):]
        head_pos, head_orient = self.human.get_pos_orient(self.human.head)
        head_pos_real, head_orient_real = self.robot.convert_to_realworld(head_pos, head_orient)
        target_pos_real, _ = self.robot.convert_to_realworld(self.target_pos)
        self.robot_force_on_human, self.spoon_force_on_human = self.get_total_force()
        self.total_force_on_human = self.robot_force_on_human + self.spoon_force_on_human
        robot_obs = np.concatenate([spoon_pos_real, spoon_orient_real, spoon_pos_real - target_pos_real, robot_joint_angles, head_pos_real, head_orient_real, [self.spoon_force_on_human]]).ravel()
        if agent == 'robot':
            return robot_obs
        if self.human.controllable:
            human_joint_angles = self.human.get_joint_angles(self.human.controllable_joint_indices)
            spoon_pos_human, spoon_orient_human = self.human.convert_to_realworld(spoon_pos, spoon_orient)
            head_pos_human, head_orient_human = self.human.convert_to_realworld(head_pos, head_orient)
            target_pos_human, _ = self.human.convert_to_realworld(self.target_pos)
            human_obs = np.concatenate([spoon_pos_human, spoon_orient_human, spoon_pos_human - target_pos_human, human_joint_angles, head_pos_human, head_orient_human, [self.robot_force_on_human, self.spoon_force_on_human]]).ravel()
            if agent == 'human':
                return human_obs
            # Co-optimization with both human and robot controllable
            return {'robot': robot_obs, 'human': human_obs}
        return robot_obs

    def reset(self):
        super(FeedingEnv, self).reset()
        # 重置跟踪变量
        self.min_spoon_mouth_distance = float('inf')
        
        # 重置评估指标变量
        self.trajectory_points = []
        self.start_time = time.time()
        self.food_drop_count = 0
        self.food_hit_human_count = 0
        self.total_energy = 0.0
        self.prev_joint_angles = None
        self.actual_distance = 0.0
        self.step_count = 0
        
        self.build_assistive_env('wheelchair')
        if self.robot.wheelchair_mounted:
            wheelchair_pos, wheelchair_orient = self.furniture.get_base_pos_orient()
            self.robot.set_base_pos_orient(wheelchair_pos + np.array(self.robot.toc_base_pos_offset[self.task]), [0, 0, -np.pi/2.0])

        # Update robot and human motor gains
        self.robot.motor_gains = self.human.motor_gains = 0.025

        joints_positions = [(self.human.j_right_elbow, -90), (self.human.j_left_elbow, -90), (self.human.j_right_hip_x, -90), (self.human.j_right_knee, 80), (self.human.j_left_hip_x, -90), (self.human.j_left_knee, 80)]
        joints_positions += [(self.human.j_head_x, self.np_random.uniform(-30, 30)), (self.human.j_head_y, self.np_random.uniform(-30, 30)), (self.human.j_head_z, self.np_random.uniform(-30, 30))]
        self.human.setup_joints(joints_positions, use_static_joints=True, reactive_force=None)

        # Create a table
        self.table = Furniture()
        self.table.init('table', self.directory, self.id, self.np_random)

        self.generate_target()

        p.resetDebugVisualizerCamera(cameraDistance=1.10, cameraYaw=40, cameraPitch=-45, cameraTargetPosition=[-0.2, 0, 0.75], physicsClientId=self.id)

        # Initialize the tool in the robot's gripper
        self.tool.init(self.robot, self.task, self.directory, self.id, self.np_random, right=True, mesh_scale=[0.08]*3)

        target_ee_pos = np.array([-0.15, -0.65, 1.15]) + self.np_random.uniform(-0.05, 0.05, size=3)
        target_ee_orient = self.get_quaternion(self.robot.toc_ee_orient_rpy[self.task])
        self.init_robot_pose(target_ee_pos, target_ee_orient, [(target_ee_pos, target_ee_orient), (self.target_pos, None)], [(self.target_pos, target_ee_orient)], arm='right', tools=[self.tool], collision_objects=[self.human, self.table, self.furniture])

        # Open gripper to hold the tool
        self.robot.set_gripper_open_position(self.robot.right_gripper_indices, self.robot.gripper_pos[self.task], set_instantly=True)

        # Place a bowl on a table
        self.bowl = Furniture()
        self.bowl.init('bowl', self.directory, self.id, self.np_random)

        if not self.robot.mobile:
            self.robot.set_gravity(0, 0, 0)
        self.human.set_gravity(0, 0, 0)
        self.tool.set_gravity(0, 0, 0)

        # p.setPhysicsEngineParameter(numSubSteps=4, numSolverIterations=10, physicsClientId=self.id)

        # Generate food
        spoon_pos, spoon_orient = self.tool.get_base_pos_orient()
        food_radius = 0.005
        food_mass = 0.001
        batch_positions = []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    batch_positions.append(np.array([i*2*food_radius-0.005, j*2*food_radius, k*2*food_radius+0.01]) + spoon_pos)
        self.foods = self.create_spheres(radius=food_radius, mass=food_mass, batch_positions=batch_positions, visual=False, collision=True)
        colors = [[60./256., 186./256., 84./256., 1], [244./256., 194./256., 13./256., 1],
                  [219./256., 50./256., 54./256., 1], [72./256., 133./256., 237./256., 1]]
        for i, f in enumerate(self.foods):
            p.changeVisualShape(f.body, -1, rgbaColor=colors[i%len(colors)], physicsClientId=self.id)
        self.total_food_count = len(self.foods)
        self.foods_active = [f for f in self.foods]

        # Enable rendering
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.id)

        # Drop food in the spoon
        for _ in range(25):
            p.stepSimulation(physicsClientId=self.id)
            
        # 记录初始位置，用于计算路径效率
        spoon_pos, _ = self.tool.get_base_pos_orient()
        self.trajectory_points.append(np.array(spoon_pos))
        self.direct_distance = np.linalg.norm(self.target_pos - np.array(spoon_pos))

        self.init_env_variables()
        return self._get_obs()

    def generate_target(self):
        # Set target on mouth
        self.mouth_pos = [0, -0.11, 0.03] if self.human.gender == 'male' else [0, -0.1, 0.03]
        head_pos, head_orient = self.human.get_pos_orient(self.human.head)
        target_pos, target_orient = p.multiplyTransforms(head_pos, head_orient, self.mouth_pos, [0, 0, 0, 1], physicsClientId=self.id)
        self.target = self.create_sphere(radius=0.01, mass=0.0, pos=target_pos, collision=False, rgba=[0, 1, 0, 1])
        self.update_targets()

    def update_targets(self):
        head_pos, head_orient = self.human.get_pos_orient(self.human.head)
        target_pos, target_orient = p.multiplyTransforms(head_pos, head_orient, self.mouth_pos, [0, 0, 0, 1], physicsClientId=self.id)
        self.target_pos = np.array(target_pos)
        self.target.set_base_pos_orient(self.target_pos, [0, 0, 0, 1])