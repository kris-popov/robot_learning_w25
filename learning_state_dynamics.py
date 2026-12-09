import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from panda_pushing_env_working import TARGET_POSE_FREE, TARGET_POSE_OBSTACLES, OBSTACLE_HALFDIMS, OBSTACLE_CENTRE, BOX_SIZE

TARGET_POSE_FREE_TENSOR = torch.as_tensor(TARGET_POSE_FREE, dtype=torch.float32)
TARGET_POSE_OBSTACLES_TENSOR = torch.as_tensor(TARGET_POSE_OBSTACLES, dtype=torch.float32)
OBSTACLE_CENTRE_TENSOR = torch.as_tensor(OBSTACLE_CENTRE, dtype=torch.float32)[:2]
OBSTACLE_HALFDIMS_TENSOR = torch.as_tensor(OBSTACLE_HALFDIMS, dtype=torch.float32)[:2]



def collect_data_random(env, num_trajectories=1000, trajectory_length=10):
    """
    Collect data from the provided environment using uniformly random exploration.
    Params:
      env: Gym environment. When available, get_shape_points() supplies the
        current object's boundary points after reset.
      num_trajectories: number of trajectories to collect
      trajectory_length: number of steps per trajectory
    Returns:
      List of dicts, each with keys:
        'states'       : np.ndarray, shape (T+1, state_dim)
        'actions'      : np.ndarray, shape (T,   action_dim)
        'shape_points' : np.ndarray, shape (N, 2), when the environment supplies points
    """
    collected_data = []
    get_shape_points = getattr(env, 'get_shape_points', None)
    for i in range(num_trajectories):
        if i % 10 == 0:
            print("iteration", i)

        states = []
        actions = []
        state = env.reset()
        states.append(state.astype(np.float32))
        trajectory = {}
        if get_shape_points is not None:
            trajectory['shape_points'] = np.array(get_shape_points(), dtype=np.float32, copy=True)

        for _ in range(trajectory_length):
            action = env.action_space.sample()
            state, reward, done, info = env.step(action)

            states.append(state.astype(np.float32))
            actions.append(action.astype(np.float32))

        trajectory['states'] = np.array(states)
        trajectory['actions'] = np.array(actions)
        collected_data.append(trajectory)

    return collected_data


def process_data_single_step(collected_data, batch_size=500, *, shape_points=None):
    """
    Process the collected data and returns a DataLoader for train and one for validation.
    The data provided is a list of trajectories (like collect_data_random output).
    Each DataLoader must load dictionary as {'state': x_t,
     'action': u_t,
     'next_state': x_{t+1},
    }
    where:
     x_t: torch.float32 tensor of shape (batch_size, state_size)
     u_t: torch.float32 tensor of shape (batch_size, action_size)
     x_{t+1}: torch.float32 tensor of shape (batch_size, state_size)

    Batches include 'shape_points' of shape (batch_size, N, 2) when provided.
    Pass shape_points as a fallback for legacy trajectories with a known shared shape.

    The data should be split in a 80-20 training-validation split.
    :param collected_data:
    :param batch_size: <int> size of the loaded batch.
    :return:

    Hints:
     - Pytorch provides data tools for you such as Dataset and DataLoader and random_split
     - You should implement SingleStepDynamicsDataset below.
        This class extends pytorch Dataset class to have a custom data format.
    """
    train_loader = None
    val_loader = None

    dataset = SingleStepDynamicsDataset(collected_data, shape_points=shape_points)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def process_data_multiple_step(collected_data, batch_size=500, num_steps=4, *, shape_points=None):
    """
    Process the collected data and returns a DataLoader for train and one for validation.
    The data provided is a list of trajectories (like collect_data_random output).
    Each DataLoader must load dictionary as
    {'state': x_t,
     'action': u_t, ..., u_{t+num_steps-1},
     'next_state': x_{t+1}, ... , x_{t+num_steps}
    }
    where:
     state: torch.float32 tensor of shape (batch_size, state_size)
     next_state: torch.float32 tensor of shape (batch_size, num_steps, state_size)
     action: torch.float32 tensor of shape (batch_size, num_steps, action_size)

    Batches include 'shape_points' of shape (batch_size, N, 2) when provided.
    Pass shape_points as a fallback for legacy trajectories with a known shared shape.

    The data should be split in a 80-20 training-validation split.
    :param collected_data:
    :param batch_size: <int> size of the loaded batch.
    :param num_steps: <int> number of steps to load the multistep data.
    :return:

    Hints:
     - Pytorch provides data tools for you such as Dataset and DataLoader and random_split
     - You should implement MultiStepDynamicsDataset below.
        This class extends pytorch Dataset class to have a custom data format.
    """
    train_loader = None
    val_loader = None

    dataset = MultiStepDynamicsDataset(collected_data, num_steps=num_steps, shape_points=shape_points)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader




class SingleStepDynamicsDataset(Dataset):
    """
    Each data sample is a dictionary containing (x_t, u_t, x_{t+1}) in the form:
    {'state': x_t,
     'action': u_t,
     'next_state': x_{t+1},
    }
    where:
     x_t: torch.float32 tensor of shape (state_size,)
     u_t: torch.float32 tensor of shape (action_size,)
     x_{t+1}: torch.float32 tensor of shape (state_size,)
    Samples also include 'shape_points' of shape (N, 2) when provided.
    """

    def __init__(self, collected_data, *, shape_points=None):
        self.data = collected_data
        self.shape_points = shape_points
        self.trajectory_length = self.data[0]['actions'].shape[0]

    def __len__(self):
        return len(self.data) * self.trajectory_length

    def __iter__(self):
        for i in range(self.__len__()):
            yield self.__getitem__(i)

    def __getitem__(self, item):
        """
        Return the data sample corresponding to the index <item>.
        :param item: <int> index of the data sample to produce.
            It can take any value in range 0 to self.__len__().
        :return: data sample corresponding to encoded as a dictionary with keys (state, action, next_state).
        The class description has more details about the format of this data sample.
        """
        x_i = item // self.trajectory_length
        u_i = item % self.trajectory_length
        trajectory = self.data[x_i]

        sample = {
            'state': torch.tensor(trajectory['states'][u_i], dtype=torch.float32),
            'action': torch.tensor(trajectory['actions'][u_i], dtype=torch.float32),
            'next_state': torch.tensor(trajectory['states'][u_i + 1], dtype=torch.float32),
        }
        points = trajectory.get('shape_points', self.shape_points)
        if points is not None:
            sample['shape_points'] = torch.as_tensor(points, dtype=torch.float32)
        return sample


class MultiStepDynamicsDataset(Dataset):
    """
    Dataset containing multi-step dynamics data.

    Each data sample is a dictionary containing (state, action, next_state) in the form:
    {'state': x_t, -- initial state of the multipstep torch.float32 tensor of shape (state_size,)
     'action': [u_t,..., u_{t+num_steps-1}] -- actions applied in the muli-step.
                torch.float32 tensor of shape (num_steps, action_size)
     'next_state': [x_{t+1},..., x_{t+num_steps} ] -- next multiple steps for the num_steps next steps.
                torch.float32 tensor of shape (num_steps, state_size)
    }
    Samples also include 'shape_points' of shape (N, 2) when provided.
    """

    def __init__(self, collected_data, num_steps=4, *, shape_points=None):
        self.data = collected_data
        self.shape_points = shape_points
        self.trajectory_length = self.data[0]['actions'].shape[0] - num_steps + 1
        self.num_steps = num_steps

    def __len__(self):
        return len(self.data) * (self.trajectory_length)

    def __iter__(self):
        for i in range(self.__len__()):
            yield self.__getitem__(i)

    def __getitem__(self, item):
        """
        Return the data sample corresponding to the index <item>.
        :param item: <int> index of the data sample to produce.
            It can take any value in range 0 to self.__len__().
        :return: data sample corresponding to encoded as a dictionary with keys (state, action, next_state).
        The class description has more details about the format of this data sample.
        """
        x_i = item // self.trajectory_length
        u_i = item % self.trajectory_length
        trajectory = self.data[x_i]
        end = u_i + self.num_steps

        sample = {
            'state': torch.tensor(trajectory['states'][u_i], dtype=torch.float32),
            'action': torch.tensor(trajectory['actions'][u_i:end], dtype=torch.float32),
            'next_state': torch.tensor(trajectory['states'][u_i + 1:end + 1], dtype=torch.float32),
        }
        points = trajectory.get('shape_points', self.shape_points)
        if points is not None:
            sample['shape_points'] = torch.as_tensor(points, dtype=torch.float32)
        return sample
    

class GeometryLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred_pose, target_pose, shape_points=None):
        """Mean distance between corresponding transformed object-frame points.

        Accepts shared points (N, 2) or (1, N, 2), or one point set per pose (B, N, 2).
        """
        if shape_points is None:
            raise ValueError("GeometryLoss requires object-frame shape_points.")
        if (shape_points.ndim not in (2, 3)
                or shape_points.shape[-1] != 2
                or shape_points.shape[-2] == 0
                or (shape_points.ndim == 3 and shape_points.shape[0] not in (1, pred_pose.shape[0]))):
            raise ValueError("shape_points must have shape (N, 2) or (B, N, 2) with N > 0.")
        shape_points = shape_points.to(pred_pose)

        def transform(pose, points):
            cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
            R = torch.stack([torch.stack([cos, -sin], dim=-1),
                             torch.stack([sin,  cos], dim=-1)], dim=-2)
            t = pose[:, :2].unsqueeze(1)
            return torch.matmul(points, R.transpose(1, 2)) + t

        transformed_pred = transform(pred_pose, shape_points)
        transformed_target = transform(target_pose, shape_points)

        return torch.mean(torch.norm(transformed_pred - transformed_target, dim=-1))





class SE2PoseLoss(nn.Module):
    """
    Compute the SE2 pose loss based on the object dimensions (block_width, block_length).
    Need to take into consideration the different dimensions of pose and orientation to aggregate them.

    Given a SE(2) pose [x, y, theta], the pose loss can be computed as:
        se2_pose_loss = MSE(x_hat, x) + MSE(y_hat, y) + rg * MSE(theta_hat, theta)
    where rg is the radious of gyration of the object.
    For a planar rectangular object of width w and length l, the radius of gyration is defined as:
        rg = ((l^2 + w^2)/12)^{1/2}

    """

    def __init__(self, block_width, block_length):
        super().__init__()
        self.w = block_width
        self.l = block_length

    def forward(self, pose_pred, pose_target, shape_points=None):
        """Compute the pose-only loss with the common rollout-loss signature."""
        se2_pose_loss = None

        rg = torch.tensor(np.sqrt(((self.w*self.w)+(self.l*self.l)) / 12), dtype=torch.float32)

        se2_pose_loss = F.mse_loss(pose_pred[:,0], pose_target[:,0]) + F.mse_loss(pose_pred[:,1], pose_target[:,1]) + (rg * F.mse_loss(pose_pred[:,2], pose_target[:,2]))

        return se2_pose_loss




class SingleStepLoss(nn.Module):

    def __init__(self, loss_fn):
        super().__init__()
        self.loss = loss_fn

    def forward(self, model, state, action, target_state, shape_points=None):
        """
        Compute the single step loss resultant of querying model with (state, action) and comparing the predictions with target_state.
        w/ shape points
        """
        single_step_loss = None

        pred_state = model(state, action)
        single_step_loss = self.loss(pred_state, target_state, shape_points)
        
        return single_step_loss




class MultiStepLoss(nn.Module):

    def __init__(self, loss_fn, discount=0.99):
        super().__init__()
        self.loss = loss_fn
        self.discount = discount

    def forward(self, model, state, actions, target_states, shape_points=None):
        """
        Compute the multi-step loss resultant of multi-querying the model from (state, action) and comparing the predictions with targets.
        """
        multi_step_loss = None

        multi_step_loss = 0.0

        num_steps = actions.shape[1]

        pred_state = state

        lambda_n = 1.0

        for i in range(num_steps):
            pred_state = model(pred_state, actions[:, i])

            step_loss = self.loss(pred_state, target_states[:, i], shape_points)
            multi_step_loss += lambda_n * step_loss

            lambda_n *= self.discount

        return multi_step_loss


class AbsoluteDynamicsModel(nn.Module):
    """
    Model the absolute dynamics x_{t+1} = f(x_{t},a_{t})
    """

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.l1 = nn.Linear(state_dim + action_dim, 100)
        self.l2 = nn.Linear(100,100)
        self.l3 = nn.Linear(100, state_dim)

        self.relu = nn.ReLU()

    def forward(self, state, action):
        """
        Compute next_state resultant of applying the provided action to provided state
        :param state: torch tensor of shape (..., state_dim)
        :param action: torch tensor of shape (..., action_dim)
        :return: next_state: torch tensor of shape (..., state_dim)
        """
        next_state = None

        input = torch.cat((state, action), dim=1)

        next_state = self.l1(input)
        next_state = self.relu(next_state)
        next_state = self.l2(next_state)
        next_state = self.relu(next_state)
        next_state = self.l3(next_state)

        return next_state


class ResidualDynamicsModel(nn.Module):
    """
    Model the residual dynamics s_{t+1} = s_{t} + f(s_{t}, u_{t})

    Observation: The network only needs to predict the state difference as a function of the state and action.
    """

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.l1 = nn.Linear(state_dim + action_dim, 100)
        self.l2 = nn.Linear(100,100)
        self.l3 = nn.Linear(100, state_dim)

        self.relu = nn.ReLU()


    def forward(self, state, action):
        """
        Compute next_state resultant of applying the provided action to provided state
        :param state: torch tensor of shape (..., state_dim)
        :param action: torch tensor of shape (..., action_dim)
        :return: next_state: torch tensor of shape (..., state_dim)
        """
        next_state = None

        input = torch.cat((state, action), 1)

        delta = self.l1(input)
        delta = self.relu(delta)
        delta = self.l2(delta)
        delta = self.relu(delta)
        delta = self.l3(delta)

        next_state = state + delta

        return next_state


def free_pushing_cost_function(state, action):
    """
    Compute the state cost for MPPI on a setup without obstacles.
    :param state: torch tensor of shape (B, state_size)
    :param action: torch tensor of shape (B, state_size)
    :return: cost: torch tensor of shape (B,) containing the costs for each of the provided states
    """
    target_pose = TARGET_POSE_FREE_TENSOR  # torch tensor of shape (3,) containing (pose_x, pose_y, pose_theta)
    cost = None

    error = state - target_pose
    Q = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0.1]])

    cost = torch.einsum('bi,ij,bj->b', error, Q, error)

    return cost


def collision_detection(state):
    """
    Checks if the state is in collision with the obstacle.
    The obstacle geometry is known and provided in obstacle_centre and obstacle_halfdims.
    :param state: torch tensor of shape (B, state_size)
    :return: in_collision: torch tensor of shape (B,) containing 1 if the state is in collision and 0 if not.
    """
    obstacle_centre = OBSTACLE_CENTRE_TENSOR  # torch tensor of shape (2,) consisting of obstacle centre (x, y)
    obstacle_dims = 2 * OBSTACLE_HALFDIMS_TENSOR  # torch tensor of shape (2,) consisting of (w_obs, l_obs)
    box_size = BOX_SIZE  # scalar for parameter w
    in_collision = None

    #in_collision = torch.tensor([0])

    distance = torch.abs(state[:, :2] - obstacle_centre)

    min_distance = 0.5 * box_size + 0.5 * obstacle_dims

    #if (distance < min_distance).all(dim=1):
    #    in_collision = torch.tensor([1])

    in_collision = (distance < min_distance).all(dim=1).float()

    return in_collision


def obstacle_avoidance_pushing_cost_function(state, action):
    """
    Compute the state cost for MPPI on a setup with obstacles.
    :param state: torch tensor of shape (B, state_size)
    :param action: torch tensor of shape (B, state_size)
    :return: cost: torch tensor of shape (B,) containing the costs for each of the provided states
    """
    target_pose = TARGET_POSE_OBSTACLES_TENSOR  # torch tensor of shape (3,) containing (pose_x, pose_y, pose_theta)
    cost = None

    error = state - target_pose
    Q = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0.1]])

    cost_quadratic = torch.einsum('bi,ij,bj->b', error, Q, error)

    cost_collision = 100 * collision_detection(state)

    cost = cost_quadratic + cost_collision

    return cost


class PushingController(object):
    """
    MPPI-based controller
    """

    def __init__(self, env, model, cost_function, num_samples=256, horizon=10):
        self.env = env
        self.model = model
        self.target_state = None
        # MPPI Hyperparameters:
        state_dim = env.observation_space.shape[0]
        u_min = torch.from_numpy(env.action_space.low)
        u_max = torch.from_numpy(env.action_space.high)
        noise_sigma = 0.05 * torch.eye(env.action_space.shape[0])
        lambda_value = 0.01
        # ---
        from mppi import MPPI
        self.mppi = MPPI(self._compute_dynamics,
                         cost_function,
                         nx=state_dim,
                         num_samples=num_samples,
                         horizon=horizon,
                         noise_sigma=noise_sigma,
                         lambda_=lambda_value,
                         u_min=u_min,
                         u_max=u_max)

    def _compute_dynamics(self, state, action):
        """
        Compute next_state using the dynamics model self.model and the provided state and action tensors
        :param state: torch tensor of shape (B, state_size)
        :param action: torch tensor of shape (B, action_size)
        :return: next_state: torch tensor of shape (B, state_size) containing the predicted states from the learned model.
        """
        next_state = self.model(state, action)
        return next_state

    def control(self, state):
        """
        Query MPPI and return the optimal action given the current state <state>
        :param state: numpy array of shape (state_size,) representing current state
        :return: action: numpy array of shape (action_size,) representing optimal action to be sent to the robot.
        TO DO:
         - Prepare the state so it can be send to the mppi controller. Note that MPPI works with torch tensors.
         - Unpack the mppi returned action to the desired format.
        """
        action = None
        state_tensor = None

        state_tensor = torch.tensor(state).unsqueeze(0)
        action_tensor = self.mppi.command(state_tensor)
        
        action = action_tensor.squeeze(0).detach().numpy()

        return action


