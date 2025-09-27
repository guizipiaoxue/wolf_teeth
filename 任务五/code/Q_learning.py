"""
Q-Learning 智能体实现
==================

在5x5格子世界中使用Q-Learning算法寻找从起点到终点的最优路径

环境设置：
- 起点(S): (0,0) 
- 终点(G): (4,4) - 奖励 +10
- 陷阱(T): 进入获得 -10 奖励并结束回合
- 空地: 每步 -1 奖励
- 越界: 保持原地不动，-1 奖励

动作空间：上(0), 下(1), 左(2), 右(3)

作者：GitHub Copilot
日期：2024年9月13日
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from collections import defaultdict
import pickle
import time

class GridWorld:
    """5x5格子世界环境"""
    
    def __init__(self):
        """初始化格子世界"""
        # 世界大小
        self.size = 5
        
        # 定义特殊位置
        self.start_pos = (0, 0)  # 起点S
        self.goal_pos = (4, 4)   # 终点G
        self.traps = [(1, 1), (1, 3), (2, 3), (3, 1)]  # 陷阱T
        
        # 动作定义：上、下、左、右
        self.actions = [0, 1, 2, 3]
        self.action_names = ['上', '下', '左', '右']
        self.action_effects = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        # 奖励设置
        self.goal_reward = 10
        self.trap_reward = -10
        self.step_reward = -1
        self.boundary_reward = -1
        
        # 当前状态
        self.current_pos = self.start_pos
        self.done = False
        
        # 创建世界地图用于可视化
        self.world_map = self._create_world_map()
        
        print("=== 格子世界环境初始化 ===")
        print(f"世界大小: {self.size}×{self.size}")
        print(f"起点位置: {self.start_pos}")
        print(f"终点位置: {self.goal_pos}")
        print(f"陷阱位置: {self.traps}")
        print(f"动作空间: {self.action_names}")
        print(f"奖励设置: 终点=+{self.goal_reward}, 陷阱={self.trap_reward}, 普通步骤={self.step_reward}")
        print("========================")
        
    def _create_world_map(self):
        """创建世界地图用于显示"""
        world_map = [['.' for _ in range(self.size)] for _ in range(self.size)]
        
        # 标记特殊位置
        world_map[self.start_pos[0]][self.start_pos[1]] = 'S'
        world_map[self.goal_pos[0]][self.goal_pos[1]] = 'G'
        
        for trap in self.traps:
            world_map[trap[0]][trap[1]] = 'T'
            
        return world_map
    
    def reset(self):
        """重置环境到初始状态"""
        self.current_pos = self.start_pos
        self.done = False
        return self.current_pos
    
    def step(self, action):
        """执行动作并返回新状态、奖励、是否结束"""
        if self.done:
            return self.current_pos, 0, True
        
        # 计算新位置
        old_pos = self.current_pos
        dr, dc = self.action_effects[action]
        new_row = old_pos[0] + dr
        new_col = old_pos[1] + dc
        
        # 检查边界
        if new_row < 0 or new_row >= self.size or new_col < 0 or new_col >= self.size:
            # 越界，保持原地不动
            reward = self.boundary_reward
            return self.current_pos, reward, False
        
        # 更新位置
        new_pos = (new_row, new_col)
        self.current_pos = new_pos
        
        # 计算奖励并检查是否结束
        if new_pos == self.goal_pos:
            reward = self.goal_reward
            self.done = True
        elif new_pos in self.traps:
            reward = self.trap_reward
            self.done = True
        else:
            reward = self.step_reward
            
        return new_pos, reward, self.done
    
    def is_terminal(self, pos):
        """检查位置是否为终点"""
        return pos == self.goal_pos or pos in self.traps
    
    def get_possible_actions(self, pos):
        """获取在给定位置的可能动作"""
        return self.actions.copy()
    
    def print_world(self, agent_pos=None, path=None):
        """打印当前世界状态"""
        display_map = [row[:] for row in self.world_map]
        
        # 标记路径
        if path:
            for pos in path:
                if pos not in [self.start_pos, self.goal_pos] and pos not in self.traps:
                    display_map[pos[0]][pos[1]] = '*'
        
        # 标记智能体位置
        if agent_pos and agent_pos != self.start_pos and agent_pos != self.goal_pos:
            if agent_pos not in self.traps:
                display_map[agent_pos[0]][agent_pos[1]] = 'A'
        
        print("\n当前世界状态:")
        print("S=起点, G=终点, T=陷阱, A=智能体, *=路径, .=空地")
        for row in display_map:
            print(' '.join(f'{cell:>2}' for cell in row))
        print()

class QLearningAgent:
    """Q-Learning智能体"""
    
    def __init__(self, env, learning_rate=0.1, discount_factor=0.9, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        """
        初始化Q-Learning智能体
        
        Args:
            env: 环境对象
            learning_rate: 学习率α
            discount_factor: 折扣因子γ
            epsilon: 探索率ε
            epsilon_decay: ε衰减率
            epsilon_min: ε最小值
        """
        self.env = env
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # 初始化Q表 - 使用嵌套字典
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # 训练统计
        self.training_rewards = []
        self.training_steps = []
        self.epsilon_history = []
        
        print("=== Q-Learning智能体初始化 ===")
        print(f"学习率α: {self.lr}")
        print(f"折扣因子γ: {self.gamma}")
        print(f"初始探索率ε: {self.epsilon}")
        print(f"ε衰减率: {self.epsilon_decay}")
        print(f"ε最小值: {self.epsilon_min}")
        print("============================")
    
    def choose_action(self, state, training=True):
        """使用ε-贪婪策略选择动作"""
        if training and random.random() < self.epsilon:
            # 探索：随机选择动作
            return random.choice(self.env.actions)
        else:
            # 利用：选择Q值最大的动作
            q_values = [self.q_table[state][action] for action in self.env.actions]
            max_q = max(q_values)
            
            # 如果有多个最大值，随机选择一个
            best_actions = [action for action in self.env.actions 
                          if self.q_table[state][action] == max_q]
            return random.choice(best_actions)
    
    def update_q_table(self, state, action, reward, next_state, done):
        """更新Q值"""
        # 当前Q值
        current_q = self.q_table[state][action]
        
        # 计算目标Q值
        if done:
            target_q = reward
        else:
            # 下一状态的最大Q值
            next_max_q = max([self.q_table[next_state][a] for a in self.env.actions])
            target_q = reward + self.gamma * next_max_q
        
        # Q-Learning更新公式
        self.q_table[state][action] = current_q + self.lr * (target_q - current_q)
    
    def train(self, episodes=1000, max_steps_per_episode=100, verbose=True):
        """训练智能体"""
        print(f"\n开始训练，总回合数: {episodes}")
        print(f"每回合最大步数: {max_steps_per_episode}")
        
        start_time = time.time()
        
        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            
            for step in range(max_steps_per_episode):
                # 选择动作
                action = self.choose_action(state, training=True)
                
                # 执行动作
                next_state, reward, done = self.env.step(action)
                
                # 更新Q表
                self.update_q_table(state, action, reward, next_state, done)
                
                # 更新状态和统计
                state = next_state
                total_reward += reward
                steps += 1
                
                if done:
                    break
            
            # 记录训练统计
            self.training_rewards.append(total_reward)
            self.training_steps.append(steps)
            self.epsilon_history.append(self.epsilon)
            
            # 衰减探索率
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
            # 打印进度
            if verbose and (episode + 1) % (episodes // 10) == 0:
                avg_reward = np.mean(self.training_rewards[-100:])
                avg_steps = np.mean(self.training_steps[-100:])
                print(f"回合 {episode + 1:4d}/{episodes}: "
                      f"平均奖励={avg_reward:6.2f}, 平均步数={avg_steps:5.1f}, "
                      f"ε={self.epsilon:.3f}")
        
        training_time = time.time() - start_time
        print(f"\n训练完成！耗时: {training_time:.2f}秒")
        print(f"最终探索率ε: {self.epsilon:.4f}")
        
        # 分析训练结果
        self._analyze_training_results()
    
    def _analyze_training_results(self):
        """分析训练结果"""
        print("\n=== 训练结果分析 ===")
        
        # 最后100回合的统计
        recent_rewards = self.training_rewards[-100:]
        recent_steps = self.training_steps[-100:]
        
        print(f"最后100回合平均奖励: {np.mean(recent_rewards):.2f}")
        print(f"最后100回合平均步数: {np.mean(recent_steps):.1f}")
        print(f"最高单回合奖励: {max(self.training_rewards):.2f}")
        print(f"最少步数完成: {min(self.training_steps)}")
        
        # 成功率统计（奖励>0表示到达终点）
        success_episodes = sum(1 for r in recent_rewards if r > 0)
        success_rate = success_episodes / len(recent_rewards) * 100
        print(f"最后100回合成功率: {success_rate:.1f}%")
    
    def test(self, episodes=10, max_steps=50, visualize=True):
        """测试训练好的智能体"""
        print(f"\n=== 测试智能体性能 ===")
        print(f"测试回合数: {episodes}")
        
        test_rewards = []
        test_steps = []
        successful_paths = []
        
        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            path = [state]
            
            print(f"\n--- 测试回合 {episode + 1} ---")
            if visualize:
                self.env.print_world(agent_pos=state)
            
            for step in range(max_steps):
                # 使用贪婪策略（不探索）
                action = self.choose_action(state, training=False)
                action_name = self.env.action_names[action]
                
                # 执行动作
                next_state, reward, done = self.env.step(action)
                
                # 记录路径
                path.append(next_state)
                total_reward += reward
                steps += 1
                
                if visualize:
                    print(f"步骤 {step + 1}: 动作={action_name}, "
                          f"位置={state}→{next_state}, 奖励={reward}")
                
                state = next_state
                
                if done:
                    break
            
            # 记录结果
            test_rewards.append(total_reward)
            test_steps.append(steps)
            
            if total_reward > 0:  # 成功到达终点
                successful_paths.append(path)
            
            print(f"回合结果: 总奖励={total_reward}, 总步数={steps}")
            
            if visualize:
                self.env.print_world(path=path)
        
        # 测试结果统计
        print(f"\n=== 测试结果统计 ===")
        print(f"平均奖励: {np.mean(test_rewards):.2f}")
        print(f"平均步数: {np.mean(test_steps):.1f}")
        print(f"成功率: {sum(1 for r in test_rewards if r > 0) / episodes * 100:.1f}%")
        
        if successful_paths:
            avg_successful_steps = np.mean([len(path) - 1 for path in successful_paths])
            print(f"成功路径平均步数: {avg_successful_steps:.1f}")
        
        return test_rewards, test_steps, successful_paths
    
    def get_optimal_policy(self):
        """获取最优策略"""
        policy = {}
        for i in range(self.env.size):
            for j in range(self.env.size):
                state = (i, j)
                if not self.env.is_terminal(state):
                    best_action = self.choose_action(state, training=False)
                    policy[state] = best_action
        return policy
    
    def print_q_table(self, decimal_places=2):
        """打印Q表"""
        print("\n=== Q表 ===")
        print("状态 → 动作: [上, 下, 左, 右]")
        
        for i in range(self.env.size):
            for j in range(self.env.size):
                state = (i, j)
                if not self.env.is_terminal(state):
                    q_values = [self.q_table[state][action] for action in self.env.actions]
                    q_str = ', '.join([f'{q:.{decimal_places}f}' for q in q_values])
                    print(f"{state}: [{q_str}]")
    
    def print_policy(self):
        """打印最优策略"""
        print("\n=== 最优策略 ===")
        policy = self.get_optimal_policy()
        
        policy_map = [['?' for _ in range(self.env.size)] for _ in range(self.env.size)]
        
        # 标记特殊位置
        policy_map[self.env.start_pos[0]][self.env.start_pos[1]] = 'S'
        policy_map[self.env.goal_pos[0]][self.env.goal_pos[1]] = 'G'
        for trap in self.env.traps:
            policy_map[trap[0]][trap[1]] = 'T'
        
        # 填入最优动作
        action_symbols = ['↑', '↓', '←', '→']
        for state, action in policy.items():
            policy_map[state[0]][state[1]] = action_symbols[action]
        
        print("S=起点, G=终点, T=陷阱")
        print("↑=上, ↓=下, ←=左, →=右")
        for row in policy_map:
            print(' '.join(f'{cell:>2}' for cell in row))
    
    def save_model(self, filename):
        """保存训练好的模型"""
        model_data = {
            'q_table': dict(self.q_table),
            'training_rewards': self.training_rewards,
            'training_steps': self.training_steps,
            'epsilon_history': self.epsilon_history,
            'hyperparameters': {
                'lr': self.lr,
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'epsilon_decay': self.epsilon_decay,
                'epsilon_min': self.epsilon_min
            }
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存到: {filename}")
    
    def load_model(self, filename):
        """加载训练好的模型"""
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        
        self.q_table = defaultdict(lambda: defaultdict(float), model_data['q_table'])
        self.training_rewards = model_data['training_rewards']
        self.training_steps = model_data['training_steps']
        self.epsilon_history = model_data['epsilon_history']
        
        # 加载超参数
        hyperparams = model_data['hyperparameters']
        self.lr = hyperparams['lr']
        self.gamma = hyperparams['gamma']
        self.epsilon = hyperparams['epsilon']
        self.epsilon_decay = hyperparams['epsilon_decay']
        self.epsilon_min = hyperparams['epsilon_min']
        
        print(f"模型已从 {filename} 加载")

def plot_training_curves(agent, save_path=None):
    """绘制训练曲线"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    episodes = range(1, len(agent.training_rewards) + 1)
    
    # 1. 训练奖励曲线
    ax1.plot(episodes, agent.training_rewards, alpha=0.6, color='blue', linewidth=0.8)
    
    # 计算移动平均
    window_size = max(1, len(agent.training_rewards) // 20)
    if len(agent.training_rewards) >= window_size:
        moving_avg = np.convolve(agent.training_rewards, 
                               np.ones(window_size)/window_size, mode='valid')
        avg_episodes = range(window_size, len(agent.training_rewards) + 1)
        ax1.plot(avg_episodes, moving_avg, color='red', linewidth=2, 
                label=f'移动平均(窗口={window_size})')
    
    ax1.set_title('训练奖励曲线')
    ax1.set_xlabel('回合数')
    ax1.set_ylabel('总奖励')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 训练步数曲线
    ax2.plot(episodes, agent.training_steps, alpha=0.6, color='green', linewidth=0.8)
    
    if len(agent.training_steps) >= window_size:
        moving_avg_steps = np.convolve(agent.training_steps, 
                                     np.ones(window_size)/window_size, mode='valid')
        ax2.plot(avg_episodes, moving_avg_steps, color='red', linewidth=2,
                label=f'移动平均(窗口={window_size})')
    
    ax2.set_title('训练步数曲线')
    ax2.set_xlabel('回合数')
    ax2.set_ylabel('步数')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. 探索率衰减曲线
    ax3.plot(episodes, agent.epsilon_history, color='orange', linewidth=2)
    ax3.set_title('探索率(ε)衰减曲线')
    ax3.set_xlabel('回合数')
    ax3.set_ylabel('探索率 ε')
    ax3.grid(True, alpha=0.3)
    
    # 4. 最近性能统计
    recent_size = min(100, len(agent.training_rewards))
    recent_rewards = agent.training_rewards[-recent_size:]
    recent_steps = agent.training_steps[-recent_size:]
    
    # 成功率统计
    success_episodes = [i for i, r in enumerate(recent_rewards) if r > 0]
    success_rate = len(success_episodes) / len(recent_rewards) * 100
    
    # 绘制最近表现的柱状图
    metrics = ['平均奖励', '平均步数', '成功率(%)', '最高奖励']
    values = [np.mean(recent_rewards), np.mean(recent_steps), 
              success_rate, max(recent_rewards)]
    
    bars = ax4.bar(metrics, values, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    ax4.set_title(f'最近{recent_size}回合性能统计')
    ax4.set_ylabel('数值')
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线已保存到: {save_path}")
    
    plt.show()

def visualize_q_values(agent, save_path=None):
    """可视化Q值"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    action_names = ['上', '下', '左', '右']
    
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    for action_idx, (ax, action_name) in enumerate(zip(axes.flat, action_names)):
        # 创建Q值矩阵
        q_matrix = np.zeros((agent.env.size, agent.env.size))
        
        for i in range(agent.env.size):
            for j in range(agent.env.size):
                state = (i, j)
                if not agent.env.is_terminal(state):
                    q_matrix[i, j] = agent.q_table[state][action_idx]
                else:
                    q_matrix[i, j] = np.nan  # 终点状态设为NaN
        
        # 绘制热力图
        sns.heatmap(q_matrix, annot=True, fmt='.2f', cmap='RdYlBu_r', 
                   ax=ax, cbar_kws={'label': 'Q值'})
        ax.set_title(f'动作: {action_name}')
        ax.set_xlabel('列')
        ax.set_ylabel('行')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Q值可视化已保存到: {save_path}")
    
    plt.show()

def main():
    """主函数"""
    print("=" * 50)
    print("Q-Learning 格子世界导航实验")
    print("=" * 50)
    
    # 创建环境
    env = GridWorld()
    env.print_world()
    
    # 创建智能体
    agent = QLearningAgent(
        env=env,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    # 训练智能体
    print("\n" + "=" * 30)
    print("开始训练阶段")
    print("=" * 30)
    
    agent.train(episodes=1000, max_steps_per_episode=100, verbose=True)
    
    # 打印学习结果
    agent.print_q_table(decimal_places=2)
    agent.print_policy()
    
    # 测试智能体
    print("\n" + "=" * 30)
    print("开始测试阶段")
    print("=" * 30)
    
    test_rewards, test_steps, successful_paths = agent.test(
        episodes=5, max_steps=50, visualize=True
    )
    
    # 绘制训练曲线
    print("\n生成训练分析图表...")
    plot_training_curves(agent, save_path='q_learning_training_curves.png')
    visualize_q_values(agent, save_path='q_learning_q_values.png')
    
    # 保存模型
    agent.save_model('q_learning_model.pkl')
    
    print("\n" + "=" * 50)
    print("Q-Learning实验完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()
