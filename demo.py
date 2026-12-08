# demo.py

# INCLUDE FILE IMPORTS HERE
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from numpngw import write_apng
from IPython.display import display
from tqdm import tqdm

from panda_pushing_env_working import PandaPushingEnv
from panda_pushing_env import PandaPushingEnv as PPE_many
from visualizers import GIFVisualizer, NotebookVisualizer
import learning_state_dynamics as lsd



'''
The goal of this script is to showcase a variety of pushing scenarios where we experiment with our parameters.

Note that Demo 4 is EXPECTED TO NOT CONVERGE, as the single contact point isn't sufficient to maneuver the U-shape around the obstacle.
Demo 5 solves this by introducing a newly parameterized action space, allowing for multiple contact points.
An in-depth analysis can be found in the report.


Demo 1 - M Shape Object, Single Step Dataset, Absolute Dynamics, No Obstacle, One Contact Point

Demo 2 - L Shape Object, Multi Step Dataset, Residual Dynamics, No Obstacle, One Contact Point

Demo 3 - M Shape Object, Multi Step Dataset, Residual Dynamics, Obstacle, One Contact Point

Demo 4 - U Shape Object, Single Step Dataset, Residual Dynamics, Obstacle, One Contact Point

Demo 5 - U Shape Object, Single Step Dataset, Residual Dynamics, Obstacle, Many Contact Points
'''



BOX_SIZE = 0.1

TARGET_POSE_FREE = np.array([0.8, 0., 0.])
TARGET_POSE_OBSTACLES = np.array([0.8, -0.1, 0.])
OBSTACLE_CENTRE = np.array([0.6, 0.2, 0.])
OBSTACLE_HALFDIMS = np.array([0.05, 0.25, 0.05])



def main():
    print("Starting demo...")
    print("Median run time: 2 Minutes (120 seconds)")
    print("Expected run time range: 2-6 Minutes (120 - 360 seconds)")
    print("Maximum Run time: 28 Minutes")

    start_time = time.time()

    ######################################################################################


    # Demo 1 - M Shape Object, Single Step Dataset, Absolute Dynamics, No Obstacle, One Contact Point

    curr_demo = 1
    print(f"Running {curr_demo}/5 demos")
    

    j = 0
    goal_reached = False
    while j < 5:
        # Setup visualizer (creates a GIF)
        visualizer = GIFVisualizer()

        # Setup environment
        env = PandaPushingEnv(
            visualizer=visualizer,
            render_non_push_motions=False,
            camera_heigh=800,
            camera_width=800,
            render_every_n_steps=5,
            shape = 'M'
        )
        env.reset()

        # Load model
        pushing_M_single_abs_dynamics_model = lsd.AbsoluteDynamicsModel(
            env.observation_space.shape[0],
            env.action_space.shape[0]
        )

        save_path = 'pushing_M_single_abs_noobs_one_model.pt'
        pushing_M_single_abs_dynamics_model.load_state_dict(torch.load(save_path))
        pushing_M_single_abs_dynamics_model.eval()

        # Setup MPPI controller
        controller = lsd.PushingController(
            env,
            pushing_M_single_abs_dynamics_model,
            lsd.free_pushing_cost_function,
            num_samples=100,
            horizon=10
        )

        # Reset environment
        state = env.reset()

        num_steps_max = 20

        for i in tqdm(range(num_steps_max)):
            action = controller.control(state)
            state, reward, done, _ = env.step(action)

            if done:
                break

        # Evaluate if goal is reached
        end_state = env.get_state()
        target_state = TARGET_POSE_FREE
        goal_distance = np.linalg.norm(end_state[:2] - target_state[:2])
        goal_reached = goal_distance < (BOX_SIZE * 1.7)

        if goal_reached:
            print("converged on try ", j)
            break
        j += 1

    print(f"GOAL REACHED: {goal_reached}")

    # Save the gif
    visualizer.get_gif(filename='demo1.gif')
    print(f"Demo {curr_demo} complete. GIF saved as demo_{curr_demo}.gif.")
    curr_demo += 1



    ######################################################################################




    # Demo 2 - L Shape Object, Multi Step Dataset, Residual Dynamics, No Obstacle, One Contact Point


    print(f"Running {curr_demo}/5 demos")

    j = 0
    goal_reached = False
    
    while j < 5:

        # Setup visualizer (creates a GIF)
        visualizer = GIFVisualizer()

        # Setup environment
        env = PandaPushingEnv(
            visualizer=visualizer,
            render_non_push_motions=False,
            camera_heigh=800,
            camera_width=800,
            render_every_n_steps=5,
            shape = 'L'
        )
        env.reset()

        # Load model
        pushing_L_multi_resid_dynamics_model = lsd.ResidualDynamicsModel(
            env.observation_space.shape[0],
            env.action_space.shape[0]
        )

        save_path = 'pushing_L_multi_resid_noobs_one_model.pt'
        pushing_L_multi_resid_dynamics_model.load_state_dict(torch.load(save_path))
        pushing_L_multi_resid_dynamics_model.eval()

        # Setup MPPI controller
        controller = lsd.PushingController(
            env,
            pushing_L_multi_resid_dynamics_model,
            lsd.free_pushing_cost_function,
            num_samples=100,
            horizon=10
        )

        # Reset environment
        state = env.reset()

        num_steps_max = 20

        for i in tqdm(range(num_steps_max)):
            action = controller.control(state)
            state, reward, done, _ = env.step(action)

            if done:
                break

        # Evaluate if goal is reached
        end_state = env.get_state()
        target_state = TARGET_POSE_FREE
        goal_distance = np.linalg.norm(end_state[:2] - target_state[:2])
        goal_reached = goal_distance < (BOX_SIZE * 1.7)

        if goal_reached:
            print("converged on try ", j)
            break
        j += 1

    print(f"GOAL REACHED: {goal_reached}")

    # Save the gif
    visualizer.get_gif(filename=f'demo{curr_demo}.gif')
    print(f"Demo {curr_demo} complete. GIF saved as demo_{curr_demo}.gif.")
    curr_demo += 1


    ######################################################################################


    print(f"Running {curr_demo}/5 demos")

    # Demo 3 - M Shape Object, Multi Step Dataset, Residual Dynamics, Obstacle, One Contact Point


    j = 0
    goal_reached = False
    
    while j < 5:
        # Setup visualizer (creates a GIF)
        visualizer = GIFVisualizer()

        # Setup environment
        env = PandaPushingEnv(
            visualizer=visualizer,
            render_non_push_motions=False,
            camera_heigh=800,
            camera_width=800,
            render_every_n_steps=5,
            shape = 'M',
            include_obstacle=True
        )
        env.reset()

        # Load model
        pushing_M_multi_resid_dynamics_model = lsd.ResidualDynamicsModel(
            env.observation_space.shape[0],
            env.action_space.shape[0]
        )

        # save_path = 'Submission/pushing_M_multi_resid_obs_one_model.pt'
        save_path = 'pushing_M_multi_resid_obs_one_model.pt'

        pushing_M_multi_resid_dynamics_model.load_state_dict(torch.load(save_path))
        pushing_M_multi_resid_dynamics_model.eval()

        # Setup MPPI controller
        controller = lsd.PushingController(
            env,
            pushing_M_multi_resid_dynamics_model,
            lsd.free_pushing_cost_function,
            num_samples=100,
            horizon=20
        )

        # Reset environment
        state = env.reset()

        num_steps_max = 20

        for i in tqdm(range(num_steps_max)):
            action = controller.control(state)
            state, reward, done, _ = env.step(action)

            if done:
                break

        # Evaluate if goal is reached
        end_state = env.get_state()
        target_state = TARGET_POSE_FREE
        goal_distance = np.linalg.norm(end_state[:2] - target_state[:2])
        goal_reached = goal_distance < (BOX_SIZE * 2)

        if goal_reached:
            print("converged on try ", j)
            break
        j += 1

    print(f"GOAL REACHED: {goal_reached}")

    # Save the gif
    visualizer.get_gif(filename=f'demo{curr_demo}.gif')
    print(f"Demo {curr_demo} complete. GIF saved as demo_{curr_demo}.gif.")
    curr_demo += 1



    ######################################################################################


    # - Demo 4 - U Shape Object, Single Step Dataset, Residual Dynamics, Obstacle, One Contact Point

    j = 0
    goal_reached = False
    
    while j < 2:
        # Setup visualizer (creates a GIF)
        visualizer = GIFVisualizer()

        # Setup environment
        env = PandaPushingEnv(
            visualizer=visualizer,
            render_non_push_motions=False,
            camera_heigh=800,
            camera_width=800,
            render_every_n_steps=5,
            shape = 'U',
            include_obstacle=True
        )
        env.reset()

        # Load model
        pushing_U_single_resid_dynamics_model = lsd.ResidualDynamicsModel(
            env.observation_space.shape[0],
            env.action_space.shape[0]
        )

        save_path = 'pushing_U_single_resid_obs_one_model.pt'

        pushing_U_single_resid_dynamics_model.load_state_dict(torch.load(save_path))
        pushing_U_single_resid_dynamics_model.eval()

        # Setup MPPI controller
        controller = lsd.PushingController(
            env,
            pushing_U_single_resid_dynamics_model,
            lsd.free_pushing_cost_function,
            num_samples=100,
            horizon=20
        )

        # Reset environment
        state = env.reset()

        num_steps_max = 20

        for i in tqdm(range(num_steps_max)):
            action = controller.control(state)
            state, reward, done, _ = env.step(action)

            if done:
                break

        # Evaluate if goal is reached
        end_state = env.get_state()
        target_state = TARGET_POSE_FREE
        goal_distance = np.linalg.norm(end_state[:2] - target_state[:2])
        goal_reached = goal_distance < (BOX_SIZE * 2)

        if goal_reached:
            print("converged on try ", j)
            break
        j += 1

    print(f"GOAL REACHED: {goal_reached}")

    # Save the gif
    visualizer.get_gif(filename=f'demo{curr_demo}.gif')
    print(f"Demo {curr_demo} complete. GIF saved as demo_{curr_demo}.gif.")
    curr_demo += 1



    ######################################################################################



    # - Demo 5 - U Shape Object, Single Step Dataset, Residual Dynamics, Obstacle, Many Contact Points


    j = 0
    goal_reached = False
    
    while j < 50:
        # Setup visualizer (creates a GIF)
        visualizer = GIFVisualizer()

        # Setup environment
        env = PPE_many(
            visualizer=visualizer,
            render_non_push_motions=False,
            camera_heigh=800,
            camera_width=800,
            render_every_n_steps=5,
            shape = 'U',
            include_obstacle=True
        )
        env.reset()

        # Load model
        pushing_U_single_resid_dynamics_model = lsd.ResidualDynamicsModel(
            env.observation_space.shape[0],
            env.action_space.shape[0]
        )

        save_path = 'pushing_U_single_resid_obs_many_model.pt'

        pushing_U_single_resid_dynamics_model.load_state_dict(torch.load(save_path))
        pushing_U_single_resid_dynamics_model.eval()

        # Setup MPPI controller
        controller = lsd.PushingController(
            env,
            pushing_U_single_resid_dynamics_model,
            lsd.free_pushing_cost_function,
            num_samples=100,
            horizon=20
        )

        # Reset environment
        state = env.reset()

        num_steps_max = 30

        for i in tqdm(range(num_steps_max)):
            action = controller.control(state)
            state, reward, done, _ = env.step(action)

            if done:
                break

        # Evaluate if goal is reached
        end_state = env.get_state()
        target_state = TARGET_POSE_FREE
        goal_distance = np.linalg.norm(end_state[:2] - target_state[:2])
        goal_reached = goal_distance < (BOX_SIZE * 2)

        print(f"GOAL REACHED: {goal_reached}")

        if goal_reached:
            print("converged on try ", j)
            break
        j += 1
    

    # Save the gif
    visualizer.get_gif(filename=f'demo{curr_demo}.gif')
    print(f"Demo {curr_demo} complete. GIF saved as demo_{curr_demo}.gif.")



    ######################################################################################


    end_time = time.time()
    print("Elapsed time: ", end_time - start_time)






if __name__ == "__main__":
    main()