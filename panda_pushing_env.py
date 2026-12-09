import gym
from gym import spaces

import os, inspect

import pybullet as p
import pybullet_data as pd
import math
import numpy as np
from tqdm import tqdm
import argparse

from shape_utils import sample_shape_boundary


# get the path to assets
# hw_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)).split('/HW3')[0], 'HW3')
hw_dir = os.path.dirname(os.path.abspath(__file__))
assets_dir = os.path.join(hw_dir, 'assets')


BOX_SIZE = 0.1

TARGET_POSE_FREE = np.array([0.8, 0., 0.])
TARGET_POSE_OBSTACLES = np.array([0.8, -0.1, 0.])
OBSTACLE_CENTRE = np.array([0.6, 0.2, 0.])
OBSTACLE_HALFDIMS = np.array([0.05, 0.25, 0.05])


class PandaPushingEnv(gym.Env):

    def __init__(self, debug=False, visualizer=None, include_obstacle=False, render_non_push_motions=True,
                 render_every_n_steps=1, camera_heigh=84, camera_width=84, shape='U'):
        self.debug = debug
        self.visualizer = visualizer
        self.include_obstacle = include_obstacle
        self.render_every_n_steps = render_every_n_steps
        if debug:
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT, options="--opengl2")
        p.setAdditionalSearchPath(pd.getDataPath())

        self.episode_step_counter = 0
        self.episode_counter = 0
        self.frames = []

        self.pandaUid = None  # panda robot arm
        self.tableUid = None  # Table where to push
        self.objectUid = None  # Pushing object
        self.targetUid = None  # Target object
        self.obstacleUid = None  # Obstacle object


        self.shape = shape
        self.object_file_path = os.path.join(assets_dir, f"objects/{shape}_shape/{shape}_shape.urdf")
        self.target_file_path = os.path.join(assets_dir, f"objects/{shape}_shape/{shape}_shape.urdf")

        self.obstacle_file_path = os.path.join(assets_dir, "objects/obstacle/obstacle.urdf")

        # self.init_panda_joint_state = [-0.028, 0.853, -0.016, -1.547, 0.017, 2.4, 2.305, 0., 0.]
        self.init_panda_joint_state = np.array([0., 0., 0., -np.pi * 0.5, 0., np.pi * 0.5, 0.])

        self.object_start_pose = None
        self.object_target_pose = None

        self.left_finger_idx = 9
        self.right_finger_idx = 10
        self.end_effector_idx = 11

        self.ik_precision_treshold = 1e-4
        self.max_ik_repeat = 50

        # Robot always face that direction
        # self.fixed_orientation = p.getQuaternionFromEuler([0., -math.pi, math.pi / 2.]) # facing towards y
        self.fixed_orientation = p.getQuaternionFromEuler([0., -math.pi, 0.])  # facing towards x

        self.delta_step_joint = 0.016

        self.close_gripper = False

        self.render_non_push_motions = render_non_push_motions
        self.is_render_on = True

        # Render camera setting
        # self.camera_height = 84
        # self.camera_width = 84
        self.camera_height = camera_heigh
        self.camera_width = camera_width

        p.resetDebugVisualizerCamera(cameraDistance=1.5, cameraYaw=0, cameraPitch=-40,
                                     cameraTargetPosition=[0.55, -0.35, 0.2])

        self.block_size = BOX_SIZE

        # Motion parameter
        self.lower_z = 0.02
        self.raise_z = 0.3
        # self.push_length = 0.02
        self.push_length = 0.1

        self.space_limits = [np.array([0.05, -0.35]), np.array([.8, 0.35])]  # xy limits
        self.observation_space = spaces.Box(low=np.array([self.space_limits[0][0], self.space_limits[0][1], -np.pi], dtype=np.float32),
                                            high=np.array([self.space_limits[1][0], self.space_limits[1][1],
                                                           np.pi], dtype=np.float32)) 

        self.num_faces = 8
        self.action_space = spaces.Box(
            low=np.array([0.0, -1, -np.pi/2, 0.0], dtype=np.float32),
            high=np.array([self.num_faces-1, 1, np.pi/2, 1.0], dtype=np.float32),
        )  

    def get_shape_points(self):
        return sample_shape_boundary(self.shape)

    def reset(self):
        self._set_object_positions()
        self.episode_counter += 1
        self.episode_step_counter = 0
        self.is_render_on = True
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)

        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)  # we will enable rendering after we loaded everything

        # Add panda to the scene
        self.pandaUid = p.loadURDF(os.path.join(assets_dir, "franka_panda/panda.urdf"), useFixedBase=True)
        for i in range(len(self.init_panda_joint_state)):
            p.resetJointState(self.pandaUid, i, self.init_panda_joint_state[i])

        # Load table
        self.tableUid = p.loadURDF(os.path.join(assets_dir, "objects/table/table.urdf"), basePosition=[0.5, 0, -0.65])
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

        # Load objects
        self.objectUid = p.loadURDF(self.object_file_path, basePosition=self.object_start_pose[:3], baseOrientation=self.object_start_pose[3:], globalScaling=1.)

        # p.changeDynamics(self.objectUid, -1, 2)
        self.targetUid = p.loadURDF(self.target_file_path, basePosition=self.object_target_pose[:3], baseOrientation=self.object_target_pose[3:], globalScaling=1., useFixedBase=True)

        if self.include_obstacle:
            self.obstacleUid = p.loadURDF(self.obstacle_file_path, basePosition=[.6, 0.2, 0], useFixedBase=True)

        p.setCollisionFilterGroupMask(self.targetUid, -1, 0, 0)  # remove collisions with targeUid
        p.setCollisionFilterPair(self.pandaUid, self.targetUid, -1, -1, 0)  # remove collision between robot and target

        p.changeVisualShape(self.targetUid, -1, rgbaColor=[0.05, 0.95, 0.05, .1])  # Change color for target

        # get inital state after reset
        state = self.get_state()
        return state

    def step(self, action):
        is_action_valid = self.check_action_valid(action)
        
        self.episode_step_counter += 1
        p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING)

        # Fix: make sure push_face is an int
        push_face = int(np.round(action[0]))
        push_location_fraction, push_angle, push_length_fraction = action[1], action[2], action[3]

        push_location = push_location_fraction * self.block_size * 0.5 * 0.95
        push_length = push_length_fraction * self.push_length

        self.push(push_location, push_angle, push_length=push_length, push_face=push_face)
        state = self.get_state()
        reward = 0.
        done = self._is_done(state)
        info = {}
        return state, reward, done, info



    def _is_done(self, state):
        done = not self.observation_space.contains(state)
        at_goal = False
        if self.include_obstacle:
            at_goal = np.sum((state - TARGET_POSE_OBSTACLES)**2) < 0.01
        else:
            at_goal = np.sum((state - TARGET_POSE_FREE)**2) < 0.01
        done = done or at_goal
        return done

    def check_action_valid(self, action):
        # check that the action is within the action space limits.
        is_action_valid = np.all((self.action_space.low <= action) & (action <= self.action_space.high))
        is_action_valid = is_action_valid or self.action_space.contains(action)
        return is_action_valid

    def lower_down(self, step_size=0.05):
        current_pos = self.get_end_effector_pos()
        target_pos = current_pos.copy()
        target_pos[-1] = self.lower_z
        self._move_ee_trajectory(target_pos, step_size=step_size)

    def raise_up(self, step_size=0.05):
        current_pos = self.get_end_effector_pos()
        target_pos = current_pos.copy()
        target_pos[-1] = self.raise_z
        self._move_ee_trajectory(target_pos, step_size=step_size)


    def planar_push(self, push_world_angle, push_length=None, step_size=0.001):
        """
        Push along a direction specified in the WORLD frame (not the block frame).
        """
        if push_length is None:
            push_length = self.push_length
        current_pos = self.get_end_effector_pos()

        delta = push_length * np.array([
            np.cos(push_world_angle),
            np.sin(push_world_angle),
            0
        ])

        target_pos = current_pos + delta
        self._move_ee_trajectory(target_pos, step_size=step_size)

    def set_planar_xy(self, xy, theta=0., step_size=0.05):
        current_z = self.get_end_effector_pos()[-1]
        target_pos = np.array([xy[0], xy[1], current_z])
        self._move_ee_trajectory(target_pos, step_size=step_size)
    


    def _execute_push(self, push_dir, push_angle, push_length, theta):
        """
        Execute the push given the push_dir string.
        theta is the current object yaw angle.
        """
        if push_dir == "planar_x":
            push_world_angle = theta + 0
        elif push_dir == "planar_y":
            push_world_angle = theta + np.pi/2
        elif push_dir == "planar_minus_y":
            push_world_angle = theta - np.pi/2
        elif push_dir == "planar_minus_x":
            push_world_angle = theta + np.pi
        else:
            raise ValueError(f"Invalid push_dir {push_dir}")

        self.planar_push(push_world_angle, push_length=push_length, step_size=0.005)


    
    def _get_push_face_start_and_dir(self, face_idx, push_location):
        """
        Return start location and push direction given the face index.
        Only perimeter side faces — horizontal planar pushes — are allowed.
        """

        if face_idx == 0:
            # bottom face, push along +X
            start_xy_bf = np.array([-0.1, push_location])
            push_dir = "planar_x"
        elif face_idx == 1:
            # left face, push along +Y
            start_xy_bf = np.array([push_location, -0.1])
            push_dir = "planar_y"
        elif face_idx == 2:
            # right face, push along -Y
            start_xy_bf = np.array([push_location, 0.1])
            push_dir = "planar_minus_y"
        elif face_idx == 3:
            # top face, push along -X
            start_xy_bf = np.array([0.1, push_location])
            push_dir = "planar_minus_x"
        elif face_idx == 4:
            # left-middle face, push along +Y
            start_xy_bf = np.array([-0.05, push_location])
            push_dir = "planar_y"
        elif face_idx == 5:
            # right-middle face, push along -Y
            start_xy_bf = np.array([0.05, push_location])
            push_dir = "planar_minus_y"
        elif face_idx == 6:
            # bottom-middle face, push along +X
            start_xy_bf = np.array([push_location, -0.05])
            push_dir = "planar_x"
        elif face_idx == 7:
            # top-middle face, push along -X
            start_xy_bf = np.array([push_location, 0.05])
            push_dir = "planar_minus_x"
        else:
            raise ValueError(f"Invalid face_idx {face_idx}")

        return start_xy_bf, push_dir



    def push(self, push_location, push_angle, push_length=None, push_face=0):
        current_block_pose = self.get_object_pos_planar()
        theta = current_block_pose[-1]
        
        if not self.render_non_push_motions:
            self.is_render_on = False

        self.raise_up()
        start_gap = 0.1

        # Compute push start point and push direction based on face
        start_xy_bf, push_dir = self._get_push_face_start_and_dir(push_face, push_location)

        w_R_bf = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        start_xy_wf = w_R_bf @ start_xy_bf + current_block_pose[:2]

        # Move robot to starting XY
        self.set_planar_xy(start_xy_wf, theta=theta)
        self.lower_down()

        # Move toward the object: pre-push
        #self.planar_push(theta, push_length=start_gap-0.015-0.5*self.block_size, step_size=0.005)
        # Compute pre-push direction based on push_dir
        if push_dir == "planar_x":
            pre_push_angle = theta + 0
        elif push_dir == "planar_minus_x":
            pre_push_angle = theta + np.pi
        elif push_dir == "planar_y":
            pre_push_angle = theta + np.pi/2
        elif push_dir == "planar_minus_y":
            pre_push_angle = theta - np.pi/2
        else:
            raise ValueError(f"Invalid push_dir {push_dir}")

        self.planar_push(pre_push_angle, push_length=start_gap-0.015-0.5*self.block_size, step_size=0.005)

        self.is_render_on = True

        # Push along selected face direction
        self._execute_push(push_dir, push_angle, push_length, theta)



    def _move_ee_trajectory(self, target_ee_pos, step_size=0.001):
        # interpolate and do ik along the trajectory to set the ee position in many places
        start_ee_pos = self.get_end_effector_pos()
        goal_error = target_ee_pos - start_ee_pos
        goal_length = np.linalg.norm(goal_error)
        goal_dir = goal_error / (goal_length + 1e-6)
        num_steps = int(goal_length // step_size)
        # move in straigh line
        for step_i in range(num_steps):
            target_ee_pos_i = start_ee_pos + step_size * step_i * goal_dir
            render_step_i = step_i % self.render_every_n_steps == 0
            self._move_robot_ee(target_ee_pos_i, render=render_step_i)
        self._move_robot_ee(target_ee_pos, render=True)

    def _move_robot_ee(self, target_ee_pos, render=True):
        # Ensure good action distance + save computation cost + make delta_step customizable without additional tuning
        distance = math.inf
        repeat_counter = 0
        while distance > self.ik_precision_treshold and repeat_counter < self.max_ik_repeat:
            computed_ik_joint_pos = p.calculateInverseKinematics(self.pandaUid, 11, target_ee_pos,
                                                                 self.fixed_orientation)
            # Set the joints
            p.setJointMotorControlArray(self.pandaUid, list(range(7)), p.POSITION_CONTROL,
                                        list(computed_ik_joint_pos[:-2]), forces=[500.0] * 7)

            # set the fingers
            p.setJointMotorControl2(self.pandaUid, self.right_finger_idx,
                                    p.POSITION_CONTROL, 0., force=450)
            p.setJointMotorControl2(self.pandaUid, self.left_finger_idx,
                                    p.POSITION_CONTROL, 0., force=500)

            p.stepSimulation()

            distance = np.linalg.norm(target_ee_pos - self.get_end_effector_pos())
            repeat_counter += 1

        if self.debug:
            self._debug_step()
            p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING)
        else:
            if render:
                self.render_frame()

    def get_state(self):
        state = self.get_object_pos_planar().astype(np.float32)
        return state

    def get_object_pose(self):
        pos, quat = p.getBasePositionAndOrientation(self.objectUid)
        pos = np.asarray(pos)
        quat = np.asarray(quat)
        object_pose = np.concatenate([pos, quat])
        return object_pose

    def get_object_pos_planar(self):
        object_pos_wf = self.get_object_pose()  # in world frame
        object_pos_planar = self._world_pose_to_planar_pose(object_pos_wf)
        return object_pos_planar

    def get_end_effector_pos(self):
        """
        :return: The end effector X, Y, Z positions.
        """
        effector_pos = np.asarray(p.getLinkState(self.pandaUid, self.end_effector_idx)[0])
        return effector_pos

    def get_all_joint_pos(self):
        """
        :return: Vector of the positions of all the joints of the robot.
        """
        joints_pos = []
        for i in range(len(self.init_panda_joint_state)):
            joints_pos.append(p.getJointState(self.pandaUid, i)[0])
        joints_pos = np.array(joints_pos)
        return joints_pos

    def _get_target_pos(self, action):
        """
            Give the target position given the action. This is put in a function to be able to modify how action are
            applied for different tasks.
        :param action: Raw action from the user.
        :return: 3d-array of the X, Y, Z target end effector position.
        """
        dx = action[0] * self.delta_step_joint
        dy = action[1] * self.delta_step_joint
        dz = action[2] * self.delta_step_joint
        current_end_effector_pos = self.get_end_effector_pos()
        # TODO: Set target pose constrained within the space limits (like Panda Haptics)
        target_pos = np.array(
            [current_end_effector_pos[0] + dx, current_end_effector_pos[1] + dy, current_end_effector_pos[2] + dz])
        return target_pos

    def render_image(self, camera_pos, camera_orn, camera_width, camera_height, nearVal=0.01, distance=0.7):
        """
        :param camera_pos:
        :param camera_orn:
        :param camera_width:
        :param camera_height:
        :return:
        """
        view_matrix = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=camera_pos,
                                                          distance=distance,
                                                          yaw=camera_orn[0],
                                                          pitch=camera_orn[1],
                                                          roll=camera_orn[2],
                                                          upAxisIndex=2)

        proj_matrix = p.computeProjectionMatrixFOV(fov=60,
                                                   aspect=float(camera_width) / camera_height,
                                                   nearVal=nearVal,
                                                   farVal=100.0)

        (_, _, px, _, _) = p.getCameraImage(width=camera_width,
                                            height=camera_height,
                                            viewMatrix=view_matrix,
                                            projectionMatrix=proj_matrix,
                                            renderer=p.ER_BULLET_HARDWARE_OPENGL,
                                            flags=p.ER_NO_SEGMENTATION_MASK)

        rgb_array = np.array(px, dtype=np.uint8)
        rgb_array = np.reshape(rgb_array, (camera_height, camera_width, 4))
        rgb_array = rgb_array[:, :, :3]
        rgb_array = np.moveaxis(rgb_array, [0, 1, 2], [1, 2, 0])
        return rgb_array

    def _debug_step(self):
        """
        Add debug code here.
        :return:
        """
        # Here we would add text and bounding boxed to the debug simulation
        p.removeAllUserDebugItems()

    def _set_object_positions(self):
        # set object initial position and final position
        # self.object_start_pos = self.cube_pos_distribution.sample()
        if self.include_obstacle:
            # with obstacles
            object_start_pose_planar = np.array([0.35, -0.1, -np.pi * 0.2])
            object_target_pose_planar = TARGET_POSE_OBSTACLES
        else:
            # free of obstacles
            object_start_pose_planar = np.array([0.4, 0., np.pi * 0.2])
            object_target_pose_planar = TARGET_POSE_FREE
        self.object_start_pose = self._planar_pose_to_world_pose(
            object_start_pose_planar)  # self.cube_pos_distribution.sample()
        self.object_target_pose = self._planar_pose_to_world_pose(object_target_pose_planar)

    def _planar_pose_to_world_pose(self, planar_pose):
        theta = planar_pose[-1]
        plane_z = 0
        world_pos = np.array([planar_pose[0], planar_pose[1], plane_z])
        quat = np.array([0., 0., np.sin(theta * 0.5), np.cos(theta * 0.5)])
        world_pose = np.concatenate([world_pos, quat])
        return world_pose

    def _world_pose_to_planar_pose(self, world_pose):
        # compute theta
        quat = world_pose[3:]
        R = quaternion_matrix(quat)[:3, :3]
        x_axis = R @ np.array([1., 0., 0.])
        theta = np.arctan2(x_axis[1], x_axis[0])
        planar_pose = np.array([world_pose[0], world_pose[1], theta])
        return planar_pose

    def render_frame(self):
        if self.debug:
            pass
        elif self.visualizer is not None:
            if self.is_render_on:
                rgb_img = self.render_image(camera_pos=[0.55, -0.35, 0.2],
                                            camera_orn=[0, -40, 0],
                                            camera_width=self.camera_width,
                                            camera_height=self.camera_height,
                                            distance=1.5)
                rgb_img = rgb_img.transpose(1, 2, 0)
                self.frames.append(rgb_img)
                if self.visualizer is not None:
                    self.visualizer.set_data(rgb_img)
        else:
            pass


_EPS = np.finfo(float).eps * 4.0


def quaternion_matrix(quaternion):
    """Return homogeneous rotation matrix from quaternion.
1176
1177      >>> R = quaternion_matrix([0.06146124, 0, 0, 0.99810947])
1178      >>> numpy.allclose(R, rotation_matrix(0.123, (1, 0, 0)))
1179      True
1180
1181      """
    q = np.array(quaternion[:4], dtype=np.float64, copy=True)
    nq = np.dot(q, q)
    if nq < _EPS:
        return np.identity(4)
    q *= math.sqrt(2.0 / nq)
    q = np.outer(q, q)
    return np.array((
        (1.0 - q[1, 1] - q[2, 2], q[0, 1] - q[2, 3], q[0, 2] + q[1, 3], 0.0),
        (q[0, 1] + q[2, 3], 1.0 - q[0, 0] - q[2, 2], q[1, 2] - q[0, 3], 0.0),
        (q[0, 2] - q[1, 3], q[1, 2] + q[0, 3], 1.0 - q[0, 0] - q[1, 1], 0.0),
        (0.0, 0.0, 0.0, 1.0)
    ), dtype=np.float64)





# DEBUG:
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--obstacle', action='store_true')
    script_args, _ = parser.parse_known_args()

    env = PandaPushingEnv(debug=script_args.debug, include_obstacle=script_args.obstacle)
    env.reset()

    for i in tqdm(range(1000)):
        action_i = env.action_space.sample()
        # action_i = np.array([0., 0., 1.])
        state, reward, done, info = env.step(action_i)
        if done:
            env.reset()
