# implementation based on https://github.com/denisyarats/pytorch_sac_ae/tree/master
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter
from collections import deque
import matplotlib.pyplot as plt  # just for saving a sample image at start
# libraries for changing .xml file (adjust camera settings)
import xml.etree.ElementTree as ET
import importlib.resources as pkg_resources
from gymnasium.envs import mujoco
from gymnasium.wrappers import RecordEpisodeStatistics, ResizeObservation, TransformObservation, GrayScaleObservation, PixelObservationWrapper


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the environment id of the task"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau_critic: float = 0.01
    """target smoothing coefficient for Critic"""
    tau_encoder: float = 0.05
    """target smoothing coefficient for Encoder"""
    batch_size: int = 128
    """the batch size of sample from the reply memory"""
    learning_starts: int = 1e3
    """timestep to start learning for SAC"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 2  # Yarats implementation  use 2.
    """the frequency of updates for the target nerworks"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""
    load_model: bool = False
    """whether to load model into the `runs/{run_name}` folder"""
    load_model_dir: str = ''
    """dir of model to load"""
    encoder_lr: float = 1e-3
    """encoder learning rate"""
    decoder_lr: float = 1e-3
    """decoder learning rate"""
    actor_lr: float = 1e-3
    """actor learning rate"""
    critic_lr: float = 1e-3
    """critic learning rate"""
    alpha_lr: float = 1e-4
    """alpha learning rate"""
    alpha_beta = 0.5
    """first moment beta for alpha"""
    decoder_w_lambda: float = 1e-7
    """decoder weight lambda"""
    decoder_l_lambda: float = 1e-6
    """decoder latent lambda"""
    decoder_frequency: int = 1
    """decoder update frequency"""
    learning_starts_autoencoder: int = 1e3  # to start the AE training first
    """timestep to start learning for autoencoder"""
    hidden_dim: int = 1024
    """critic and actor hidden dimension"""
    init_temperature: float = 0.1
    """determines initial value of alpha"""
    adjust_camera: bool = True
    """if update camera settings"""
    camera_fovy: str = '15'
    """camera fovy parameter (adjust zoom)"""
    camera_pos: str = '0 -7 0'
    """camera pos parameter"""
    gray_scale: bool = True
    """convert image to grayscale"""
    action_repeat: int = 4
    """crucial hyperparameter"""
    image_size: tuple[int, int] = (84, 84)
    """size of the environment image"""


##################### ENCODER #####################


def tie_weights(src, trg):
    '''
    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/encoder.py
    '''
    assert type(src) == type(trg)
    trg.weight = src.weight
    trg.bias = src.bias


class PixelEncoder(nn.Module):
    """
    Convolutional encoder of pixels observations.

    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/encoder.py
    Modified so that accepts out_dim
    """

    def __init__(self, obs_shape, feature_dim, out_dim, num_layers=2, num_filters=32):
        super().__init__()

        assert len(obs_shape) == 3

        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.out_dim = out_dim

        self.convs = nn.ModuleList(
            [nn.Conv2d(obs_shape[0], num_filters, 3, stride=2)]
        )
        for i in range(num_layers - 1):
            self.convs.append(nn.Conv2d(num_filters, num_filters, 3, stride=1))

        # self.fc = nn.Linear(num_filters * out_dim * out_dim, self.feature_dim)
        self.fc = nn.Linear(self.out_dim, self.feature_dim)
        self.ln = nn.LayerNorm(self.feature_dim)

        self.outputs = dict()

    def reparameterize(self, mu, logstd):
        std = torch.exp(logstd)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward_conv(self, obs):
        obs = obs / 255.
        self.outputs['obs'] = obs
        conv = torch.relu(self.convs[0](obs))
        self.outputs['conv1'] = conv

        for i in range(1, self.num_layers):
            conv = torch.relu(self.convs[i](conv))
            self.outputs['conv%s' % (i + 1)] = conv

        h = conv.view(conv.size(0), -1)
        return h

    def forward(self, obs, detach=False):
        h = self.forward_conv(obs)

        if detach:
            h = h.detach()

        h_fc = self.fc(h)
        self.outputs['fc'] = h_fc

        h_norm = self.ln(h_fc)
        self.outputs['ln'] = h_norm

        out = torch.tanh(h_norm)
        self.outputs['tanh'] = out

        return out

    def copy_conv_weights_from(self, source):
        """Tie convolutional layers"""
        # only tie conv layers
        for i in range(self.num_layers):
            tie_weights(src=source.convs[i], trg=self.convs[i])


_AVAILABLE_ENCODERS = {'pixel': PixelEncoder}


def make_encoder(
    encoder_type, obs_shape, feature_dim, out_dim, num_layers, num_filters
):
    assert encoder_type in _AVAILABLE_ENCODERS
    return _AVAILABLE_ENCODERS[encoder_type](
        obs_shape, feature_dim, out_dim, num_layers, num_filters
    )
###################################################

##################### DECODER #####################


class PixelDecoder(nn.Module):
    """
    Convolutional decoder of pixels observations.

    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/decoder.py
    Modified so that accepts out_dim
    Modified on forward
    """

    def __init__(self, obs_shape, feature_dim,  out_dim, out_dim_w, out_dim_h,
                 num_layers=2, num_filters=32):
        super().__init__()

        self.num_layers = num_layers
        self.num_filters = num_filters
        self.out_dim = out_dim
        self.out_dim_w = out_dim_w
        self.out_dim_h = out_dim_h

        # self.fc = nn.Linear(
        #     feature_dim, num_filters * self.out_dim * self.out_dim
        # )

        self.fc = nn.Linear(
            feature_dim, out_dim
        )

        self.deconvs = nn.ModuleList()

        for i in range(self.num_layers - 1):
            self.deconvs.append(
                nn.ConvTranspose2d(num_filters, num_filters, 3, stride=1)
            )
        self.deconvs.append(
            nn.ConvTranspose2d(
                # change padding to (1,0) depending on image size and subsetting
                num_filters, obs_shape[0], 3, stride=2, output_padding=(1, 1)
            )
        )

        self.outputs = dict()

    def forward(self, h):
        h = torch.relu(self.fc(h))
        self.outputs['fc'] = h
        deconv = h.view(-1, self.num_filters, self.out_dim_w, self.out_dim_h)
        self.outputs['deconv1'] = deconv

        for i in range(0, self.num_layers - 1):
            deconv = torch.relu(self.deconvs[i](deconv))
            self.outputs['deconv%s' % (i + 1)] = deconv

        obs = self.deconvs[-1](deconv)
        self.outputs['obs'] = obs

        return obs


_AVAILABLE_DECODERS = {'pixel': PixelDecoder}


def make_decoder(
    decoder_type, obs_shape, feature_dim, out_dim, out_dim_w, out_dim_h, num_layers, num_filters
):
    assert decoder_type in _AVAILABLE_DECODERS
    return _AVAILABLE_DECODERS[decoder_type](
        obs_shape, feature_dim, out_dim, out_dim_w, out_dim_h, num_layers, num_filters
    )

##################### DECODER #####################

##################### W INIT ######################


def weight_init(m):
    """Custom weight init for Conv2D and Linear layers.

    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
    """
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        # delta-orthogonal init from https://arxiv.org/pdf/1806.05393.pdf
        assert m.weight.size(2) == m.weight.size(3)
        m.weight.data.fill_(0.0)
        m.bias.data.fill_(0.0)
        mid = m.weight.size(2) // 2
        gain = nn.init.calculate_gain('relu')
        nn.init.orthogonal_(m.weight.data[:, :, mid, mid], gain)
##################### W INIT ######################

# ALGO LOGIC: initialize agent here:

################### CONV CRITIC ###################


class QFunction(nn.Module):
    """MLP for q-function.

    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
    """

    def __init__(self, obs_dim, action_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs, action):
        assert obs.size(0) == action.size(0)

        obs_action = torch.cat([obs, action], dim=1)
        return self.trunk(obs_action)


class Critic(nn.Module):
    """Critic network, employes two q-functions.

    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
    """

    def __init__(
        self, obs_shape, action_shape, hidden_dim, encoder_type,
        encoder_feature_dim, out_dim, num_layers, num_filters
    ):
        super().__init__()

        self.encoder = make_encoder(
            encoder_type, obs_shape, encoder_feature_dim, out_dim, num_layers,
            num_filters
        )

        self.Q1 = QFunction(
            self.encoder.feature_dim, action_shape[0], hidden_dim
        )
        self.Q2 = QFunction(
            self.encoder.feature_dim, action_shape[0], hidden_dim
        )

        self.outputs = dict()
        self.apply(weight_init)

    def forward(self, obs, action, detach_encoder=False):
        # detach_encoder allows to stop gradient propogation to encoder
        obs = self.encoder(obs, detach=detach_encoder)

        q1 = self.Q1(obs, action)
        q2 = self.Q2(obs, action)

        self.outputs['q1'] = q1
        self.outputs['q2'] = q2

        return q1, q2
#################################################


############## CONV ACTOR #######################

def gaussian_logprob(noise, log_std):
    """Compute Gaussian log probability.
    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
    """
    residual = (-0.5 * noise.pow(2) - log_std).sum(-1, keepdim=True)
    return residual - 0.5 * np.log(2 * np.pi) * noise.size(-1)


def squash(mu, pi, log_pi):
    """Apply squashing function.
    See appendix C from https://arxiv.org/pdf/1812.05905.pdf.
    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
    """
    mu = torch.tanh(mu)
    if pi is not None:
        pi = torch.tanh(pi)
    if log_pi is not None:
        log_pi -= torch.log(F.relu(1 - pi.pow(2)) + 1e-6).sum(-1, keepdim=True)
    return mu, pi, log_pi


class Actor(nn.Module):
    """MLP actor network.

    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
    """

    def __init__(
        self, obs_shape, action_shape, hidden_dim, encoder_type,
        encoder_feature_dim, out_dim, log_std_min,
        log_std_max, num_layers, num_filters
    ):
        super().__init__()

        self.encoder = make_encoder(
            encoder_type, obs_shape, encoder_feature_dim, out_dim,
            num_layers, num_filters
        )

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.trunk = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2 * action_shape[0])
        )

        self.outputs = dict()
        self.apply(weight_init)

    def forward(
        self, obs, compute_pi=True, compute_log_pi=True, detach_encoder=False
    ):
        obs = self.encoder(obs, detach=detach_encoder)

        mu, log_std = self.trunk(obs).chunk(2, dim=-1)

        # constrain log_std inside [log_std_min, log_std_max]
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (
            self.log_std_max - self.log_std_min
        ) * (log_std + 1)

        self.outputs['mu'] = mu
        self.outputs['std'] = log_std.exp()

        if compute_pi:
            std = log_std.exp()
            noise = torch.randn_like(mu)
            pi = mu + noise * std
        else:
            pi = None
            entropy = None

        if compute_log_pi:
            log_pi = gaussian_logprob(noise, log_std)
        else:
            log_pi = None

        mu, pi, log_pi = squash(mu, pi, log_pi)

        return mu, pi, log_pi, log_std

################################################

############## FRAMESTACK ######################


class FrameStack(gym.Wrapper):
    '''
    From https://github.com/denisyarats/pytorch_sac_ae/blob/master/utils.py
    Modified to recieve gym envs and to do the image preprocessing steps
    '''

    def __init__(self, env, k, env_id, preprocessing_steps):
        gym.Wrapper.__init__(self, env)
        self._k = k
        self.env_id = env_id
        self.preprocessing_steps = preprocessing_steps
        self._frames = deque([], maxlen=k)
        self.img, _ = env.reset()
        self.image_preprocessing()

        self.shp = self.img.shape

        # save sample image
        if self.preprocessing_steps['gray_scale']:

            self.observation_space = gym.spaces.Box(
                low=0,
                high=1,
                shape=((k,) + self.shp),
                dtype=env.observation_space.dtype
            )

            plt.imshow(self.img)
        else:

            self.observation_space = gym.spaces.Box(
                low=0,
                high=1,
                # recall img.transpose(2, 0, 1) on self.image_preprocessing()
                shape=((self.shp[0] * k,) + self.shp[1:]),
                dtype=env.observation_space.dtype
            )

            plt.imshow(self.img.transpose(1, 2, 0))

        plt.title("Final Preprocessed Image")
        plt.savefig('sample_image.png')

        # this is not needed since here truncation is separated from termination
        # self._max_episode_steps = env._max_episode_steps used in Yarats et al. (2020) implementation to allow infinite bootstrap, comment here because of problems with gym.wrappers.RecordEpisodeStatistics(env)

    def image_preprocessing(self):

        if not self.preprocessing_steps['gray_scale']:
            self.img = self.img.transpose(2, 0, 1)

    def reset(self, seed=None):
        self.img, _ = self.env.reset(seed=seed)
        self.image_preprocessing()
        for _ in range(self._k):
            self._frames.append(self.img)
        return self._get_obs()

    def step(self, action):
        self.img, rewards, terminated, truncated, info = self.env.step(
            action)
        self.image_preprocessing()

        self._frames.append(self.img)
        return self._get_obs(), rewards, terminated, truncated, info

    def _get_obs(self):
        assert len(self._frames) == self._k
        if self.preprocessing_steps['gray_scale']:
            return np.array(list(self._frames))
        else:
            return np.concatenate(list(self._frames), axis=0)

    def _render(self):
        return self.env.render()

######################################################

############### REPLAY BUFFER ########################


class ReplayBuffer(object):
    """Buffer to store environment transitions."""

    def __init__(self, obs_shape, action_shape, capacity, batch_size, device):
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device

        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.last_save = 0
        self.full = False

    def add(self, obs, action, reward, next_obs, done):
        # try to prevent the following TypeError: Cannot cast array data from dtype('float64') to dtype('uint8') according to the rule 'same_kind'
        # pixels obs as uint8
        obs = obs.astype(np.uint8)
        next_obs = next_obs.astype(np.uint8)

        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self):
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=self.batch_size
        )

        obses = torch.as_tensor(self.obses[idxs], device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(
            self.next_obses[idxs], device=self.device
        ).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)

        return obses, actions, rewards, next_obses, not_dones

    def save(self, save_dir):
        if self.idx == self.last_save:
            return
        path = os.path.join(save_dir, '%d_%d.pt' % (self.last_save, self.idx))
        payload = [
            self.obses[self.last_save:self.idx],
            self.next_obses[self.last_save:self.idx],
            self.actions[self.last_save:self.idx],
            self.rewards[self.last_save:self.idx],
            self.not_dones[self.last_save:self.idx]
        ]
        self.last_save = self.idx
        torch.save(payload, path)

    def load(self, save_dir):
        chunks = os.listdir(save_dir)
        chucks = sorted(chunks, key=lambda x: int(x.split('_')[0]))
        for chunk in chucks:
            start, end = [int(x) for x in chunk.split('.')[0].split('_')]
            path = os.path.join(save_dir, chunk)
            payload = torch.load(path)
            assert self.idx == start
            self.obses[start:end] = payload[0]
            self.next_obses[start:end] = payload[1]
            self.actions[start:end] = payload[2]
            self.rewards[start:end] = payload[3]
            self.not_dones[start:end] = payload[4]
            self.idx = end
########################################################


if __name__ == "__main__":
    import stable_baselines3 as sb3

    if sb3.__version__ < "2.0":
        raise ValueError(
            """Ongoing migration: run the following command to install the new dependencies:
poetry run pip install "stable_baselines3==2.0.0a1"
"""
        )

    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % (
            "\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f'device: {device}')
    ################### ENV #########################

    if args.adjust_camera:
        # change .xml file camera parameters to adjust zoom or camera position
        path_to_env = str(pkg_resources.files(mujoco)) + '\\assets\\'
        xml_file = {"HalfCheetah-v4": 'half_cheetah.xml',  # fovy '15', pos '0 -7 0'
                    "Humanoid-v4": 'humanoid.xml',  # fovy '22', pos  '0 -5 -0.5'
                    'Hopper-v4': 'hopper.xml',
                    'Walker2d-v4': 'walker2d.xml',
                    'Ant-v4': 'ant.xml'}
        path_to_env += xml_file[args.env_id]
        tree = ET.parse(path_to_env)
        root = tree.getroot()
        camera = root.find(".//camera[@name='track']")
        if camera is not None:
            # Change the value of an attribute
            camera.set('fovy', str(args.camera_fovy))
            camera.set('pos', args.camera_pos)

        tree.write(path_to_env)

    try:
        env = gym.make(args.env_id,  render_mode='rgb_array',
                       frame_skip=args.action_repeat)
    except Exception as e:
        print("environment script needs to be update to accept the frame_skip (action repeat) argument")
        env = gym.make(args.env_id,  render_mode='rgb_array')

    print(f'frame skip (action repeat): {env.frame_skip}, dt: {env.dt}')

    ########## CHANGE FLOOR COLOR ################
    # Access the MuJoCo model and data
    model = env.unwrapped.model
    data = env.unwrapped.data
    # Find the index of the floor geom by its name
    try:
        floor_id = model.geom("floor").id
        # Change the RGBA values of the floor geom
        # The format is RGBA, with values between 0.0 and 1.0
        model.geom_rgba[floor_id] = np.array(
            [0.0, 0.0, 0.0, 0.0])  # This sets the color to green
    except Exception as e:
        print("environment does not have a floor")

    ##############################################

    preprocessing_steps = {'gray_scale': args.gray_scale}
    env.action_space.seed(args.seed)

    env = RecordEpisodeStatistics(env)

    #### if gymnasium >= 1.0.0 ####
    # env = AddRenderObservation(env, render_only=True)
    # env = ResizeObservation(env, (84, 84))
    # env = GrayscaleObservation(env)
    # env = FrameStackObservation(env, 3, padding_type='zero')

    # set env so that obs are images
    env = PixelObservationWrapper(env, pixels_only=True)
    env = TransformObservation(env, lambda obs: obs['pixels'])
    env.observation_space = env.observation_space['pixels']
    env = ResizeObservation(env, args.image_size)

    if args.gray_scale:
        env = GrayScaleObservation(env)
    env = FrameStack(env, k=3, env_id=args.env_id,
                     preprocessing_steps=preprocessing_steps)
    assert env.action_space.low.min() >= -1
    assert env.action_space.high.max() <= 1

    ################## REPLACE MAX ACTION FOR SIMPLE ENV ###########
    # for humanoid all values of the action space high are 0.4
    # for half cheetah all values of the action space high are 1
    max_action = float(env.action_space.high[0])
    ################## REPLACE MAX ACTION FOR SIMPLE ENV ###########

    ############## DEFINE INPUT VARIABLES #########################
    obs_shape = env.observation_space.shape
    action_shape = env.action_space.shape
    hidden_dim = args.hidden_dim
    encoder_type = 'pixel'
    encoder_feature_dim = 50
    actor_log_std_min = -10
    actor_log_std_max = 2
    num_layers = 4
    num_filters = 32

    ##### out_dim calculator for the input size of the linear layer #######
    ##### must have the same architecture as the pixel encoder ######
    def out_dim_calc(input_size, stride, kernel_size=3, padding=0):
        # int required to prevent pytorch error: argument 'size' failed to unpack the object at pos 2 with error "type must be tuple of ints,but got numpy.float64"
        return int(np.floor((input_size - kernel_size + 2*padding)/stride) + 1)

    img_shape = env.shp
    if not args.gray_scale:
        # order shape to (width, height, colours)
        img_shape = list(img_shape)
        img_shape = tuple(img_shape[1:] + [img_shape[0]])

    # first layer (stride = 2)
    out_dim_w = out_dim_calc(img_shape[0], 2)
    for i in range(num_layers-1):
        out_dim_w = out_dim_calc(out_dim_w, 1)

    out_dim_h = out_dim_calc(img_shape[1], 2)
    for i in range(num_layers-1):
        out_dim_h = out_dim_calc(out_dim_h, 1)

    # get out_dim for the standard layer
    out_dim = int(out_dim_h*out_dim_w*num_filters)
    print(f'out_dim: {out_dim}')
    ############## DEFINE INPUT VARIABLES #########################

    actor = Actor(
        obs_shape, action_shape, hidden_dim, encoder_type,
        encoder_feature_dim, out_dim, actor_log_std_min, actor_log_std_max,
        num_layers, num_filters
    ).to(device)
    # define like this to make minimal changes to the cleanRL code
    critic = Critic(
        obs_shape, action_shape, hidden_dim, encoder_type,
        encoder_feature_dim, out_dim, num_layers, num_filters
    ).to(device)

    decoder_type = 'pixel'
    decoder = make_decoder(
        decoder_type, obs_shape, encoder_feature_dim, out_dim, out_dim_w, out_dim_h,
        num_layers, num_filters).to(device)
    decoder.apply(weight_init)

    ########### LOAD MODEL #################

    if args.load_model:
        loaded_params = torch.load(args.load_model_dir)
        actor_params = loaded_params[0]
        critic_params = loaded_params[1]
        decoder_params = loaded_params[2]

        print('actor, critic and decoder params loaded...')

        actor.load_state_dict(actor_params)
        critic.load_state_dict(critic_params)
        decoder.load_state_dict(decoder_params)
    ########### LOAD MODEL #################

    critic_target = Critic(
        obs_shape, action_shape, hidden_dim, encoder_type,
        encoder_feature_dim, out_dim, num_layers, num_filters
    ).to(device)

    critic_target.load_state_dict(critic.state_dict())

    #####   TIE ENCODERS #######
    actor.encoder.copy_conv_weights_from(critic.encoder)
    #####   TIE ENCODERS #######

    ######## ALPHA ##############
    init_temperature = args.init_temperature
    log_alpha = torch.tensor(np.log(init_temperature)).to(device)
    log_alpha.requires_grad = True
    # set target entropy to -|A|
    target_entropy = -np.prod(action_shape)
    ####### ALPHA ###############

    encoder_lr = args.encoder_lr
    # optimizer for critic encoder for reconstruction loss
    encoder_optimizer = torch.optim.Adam(
        critic.encoder.parameters(), lr=encoder_lr
    )

    decoder_lr = args.decoder_lr
    decoder_weight_lambda = args.decoder_w_lambda
    # optimizer for decoder
    decoder_optimizer = torch.optim.Adam(
        decoder.parameters(),
        lr=decoder_lr,
        weight_decay=decoder_weight_lambda
    )

    actor_lr = args.actor_lr
    actor_beta = 0.9
    actor_optimizer = torch.optim.Adam(
        actor.parameters(), lr=actor_lr, betas=(actor_beta, 0.999)
    )

    critic_lr = args.critic_lr
    critic_beta = 0.9
    critic_optimizer = torch.optim.Adam(
        critic.parameters(), lr=critic_lr, betas=(critic_beta, 0.999)
    )

    #### CHANGE ALPHA UPDATE ##########
    alpha_lr = args.alpha_lr
    alpha_beta = args.alpha_beta
    log_alpha_optimizer = torch.optim.Adam(
        [log_alpha], lr=alpha_lr, betas=(alpha_beta, 0.999)
    )
    #### CHANGE ALPHA UPDATE ##########

    #### ADJUST OF SIMPLE ENV ##########
    env.observation_space.dtype = np.float32

    replay_buffer_capacity = args.buffer_size
    batch_size = args.batch_size
    replay_buffer = ReplayBuffer(
        obs_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        capacity=replay_buffer_capacity,
        batch_size=batch_size,
        device=device
    )
    #### ADJUST OF SIMPLE ENV ##########

    actor.train()
    critic.train()
    decoder.train()
    critic_target.train()

    discount = 0.99

    def preprocess_obs(obs, bits=5):
        """Preprocessing image, see https://arxiv.org/abs/1807.03039.
        From https://github.com/denisyarats/pytorch_sac_ae/blob/master/utils.py
        """
        bins = 2**bits
        assert obs.dtype == torch.float32
        if bits < 8:
            obs = torch.floor(obs / 2**(8 - bits))
        obs = obs / bins
        obs = obs + torch.rand_like(obs) / bins
        obs = obs - 0.5
        return obs

    decoder_latent_lambda = 1e-6

    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs = env.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):

        if global_step < args.learning_starts:
            action = env.action_space.sample()
        else:
            ####### NOT 100% THE SAME AS ORIGINAL IMPLEMENTATION ############
            actor.eval()  # not as original implementation does
            critic.eval()
            decoder.eval()
            critic_target.eval()
            # same as sample_action() in https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
            with torch.no_grad():
                # do not use FloatTensor: https://discuss.pytorch.org/t/typeerror-expected-tensoroptions-dtype-float-device-cpu-layout-strided-requires-grad-false-default-pinned-memory-false-default-memory-format-nullopt/159558
                # obs_torch = torch.FloatTensor(obs).to(device)
                # using rather
                # obs_torch = torch.cuda.FloatTensor(obs).to(device)
                # UserWarning: The torch.cuda.*DtypeTensor constructors are no longer recommended. It's best to use methods such as torch.tensor(data, dtype=*, device='cuda') to create tensors. (Triggered internally at ../torch/csrc/tensor/python_tensor.cpp:78.)
                obs_torch = torch.tensor(obs, dtype=torch.float).to(device)
                obs_torch = obs_torch.unsqueeze(0)
                mu, pi, _, _ = actor(obs_torch, compute_log_pi=False)
                action = pi.cpu().data.numpy().flatten()
            ####### NOT 100% THE SAME AS ORIGINAL IMPLEMENTATION ############

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminated, truncated, infos = env.step(action)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        ######## CHECK FOR INFO ######################
        if terminated or truncated:
            print(
                f"global_step={global_step}, episodic_return={infos['episode']['r']}")
            writer.add_scalar("charts/episodic_return",
                              infos["episode"]["r"], global_step)
            writer.add_scalar("charts/episodic_length",
                              infos["episode"]["l"], global_step)

        ######## CHECK FOR INFO ######################

        # SAC+AE does not use vectorised environments (gym.vector.SyncVectorEnv()).
        # from: https://gymnasium.farama.org/v0.29.0/api/experimental/vector/#gymnasium.experimental.vector.VectorEnv.step
        # As the vector environments autoreset for a terminating and truncating
        # sub-environments, the returned observation and info is not the final step’s
        # observation or info which is instead stored in info as “final_observation”
        # and “final_info”.

        # Thus 'final_observation' must no be handled. However the enviroment must be .reset()
        # WITH NO SEED (more below), after each truncation or termination.

        # A detailed explanation from https://gymnasium.farama.org/api/vector/:
        # Vector environments can provide a linear speed-up in the steps taken per second through
        # sampling multiple sub-environments at the same time. To prevent terminated environments waiting
        # until all sub-environments have terminated or truncated, the vector environments autoreset
        # sub-environments after they terminate or truncated. As a result, the final step’s observation
        # and info are overwritten by the reset’s observation and info. Therefore, the observation and
        # info for the final step of a sub-environment is stored in the info parameter,
        # using “final_observation” and “final_info” respectively.

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()

        # if truncated:
        #    real_next_obs = infos["final_observation"]

        replay_buffer.add(obs, action, rewards,
                          real_next_obs, terminated)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        ####### RESET ENVIRONMENT ################
        if terminated or truncated:
            # Usually, you want to pass an integer right after the environment has been initialized and then never again.
            # https://gymnasium.farama.org/api/env/#gymnasium.Env.reset
            obs = env.reset(seed=None)  # WITHOUT A SEED

        ####### RESET ENVIRONMENT ################

        # ALGO LOGIC: training.
        ########## START DECODER TRAINING ##################
        if global_step > args.learning_starts_autoencoder:
            actor.train()
            critic.train()
            decoder.train()
            critic_target.train()
            ############ START SAC TRAINING ###################
            if global_step > args.learning_starts:
                buffer_sample = {}
                # be careful with names, in order to not replace obs above
                buffer_sample_obs, buffer_sample_action, buffer_sample_reward, buffer_sample_next_obs, buffer_sample_not_done = replay_buffer.sample()
                ################ CRITIC UPDATE #######################
                # sames as update_critic() in https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
                # target_Q adapted for replay buffer data
                with torch.no_grad():
                    _, policy_action, log_pi, _ = actor(buffer_sample_next_obs)
                    target_Q1, target_Q2 = critic_target(
                        buffer_sample_next_obs, policy_action)
                    target_V = torch.min(target_Q1,
                                         target_Q2) - log_alpha.exp().detach() * log_pi
                    target_Q = buffer_sample_reward + \
                        (buffer_sample_not_done * discount * target_V)
                ################ CRITIC UPDATE #######################

                # get current Q estimates
                current_Q1, current_Q2 = critic(
                    buffer_sample_obs, buffer_sample_action)
                critic_loss = F.mse_loss(current_Q1,
                                         target_Q) + F.mse_loss(current_Q2, target_Q)

                # Optimize the critic
                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

                if global_step % args.policy_frequency == 0:  # TD 3 Delayed update support
                    for _ in range(
                        args.policy_frequency
                    ):  # compensate for the delay by doing 'actor_update_interval' instead of 1

                        # same as update_actor_and_alpha() in https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py

                        # detach encoder, so we don't update it with the actor loss
                        _, pi, log_pi, log_std = actor(
                            buffer_sample_obs, detach_encoder=True)
                        actor_Q1, actor_Q2 = critic(
                            buffer_sample_obs, pi, detach_encoder=True)

                        actor_Q = torch.min(actor_Q1, actor_Q2)
                        actor_loss = (log_alpha.exp().detach()
                                      * log_pi - actor_Q).mean()

                        # entropy = 0.5 * log_std.shape[1] * (1.0 + np.log(2 * np.pi)
                        #                                     ) + log_std.sum(dim=-1)

                        # optimize the actor
                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        actor_optimizer.step()

                        log_alpha_optimizer.zero_grad()
                        alpha_loss = (log_alpha.exp() *
                                      (-log_pi - target_entropy).detach()).mean()
                        alpha_loss.backward()
                        log_alpha_optimizer.step()

                # update the target networks
                if global_step % args.target_network_frequency == 0:
                    for param, target_param in zip(critic.Q1.parameters(), critic_target.Q1.parameters()):
                        target_param.data.copy_(
                            args.tau_critic * param.data + (1 - args.tau_critic) * target_param.data)
                    for param, target_param in zip(critic.Q1.parameters(), critic_target.Q2.parameters()):
                        target_param.data.copy_(
                            args.tau_critic * param.data + (1 - args.tau_critic) * target_param.data)
                    ############## ADD TARGET ENCODER UPDATE ##########################
                    for param, target_param in zip(critic.encoder.parameters(), critic_target.encoder.parameters()):
                        target_param.data.copy_(
                            args.tau_encoder * param.data + (1 - args.tau_encoder) * target_param.data)
                    ############## ADD TARGET ENCODER UPDATE ##########################

                if global_step % 100 == 0:
                    writer.add_scalar("losses/qf1_values",
                                      target_Q1.mean().item(), global_step)
                    writer.add_scalar("losses/qf2_values",
                                      target_Q2.mean().item(), global_step)
                    writer.add_scalar("losses/qf_loss",
                                      critic_loss.item() / 2.0, global_step)
                    writer.add_scalar("losses/actor_loss",
                                      actor_loss.item(), global_step)
                    writer.add_scalar(
                        "losses/alpha", log_alpha.exp(), global_step)
                    print("SPS:", int(global_step / (time.time() - start_time)))
                    writer.add_scalar(
                        "charts/SPS", int(global_step / (time.time() - start_time)), global_step)
                    writer.add_scalar("losses/alpha_loss",
                                      alpha_loss.item(), global_step)

                ######### DECODER UPDATE ###################
                if global_step % args.decoder_frequency == 0:
                    # same as update_decoder() in https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py
                    h = critic.encoder(buffer_sample_obs)
                    target_obs = buffer_sample_obs.clone()

                    if target_obs.dim() == 4:
                        # preprocess images to be in [-0.5, 0.5] range
                        target_obs = preprocess_obs(target_obs)

                    rec_obs = decoder(h)
                    rec_loss = F.mse_loss(target_obs, rec_obs)

                    # add L2 penalty on latent representation following Yarats et al. (2020) implementation
                    # see https://arxiv.org/pdf/1903.12436.pdf
                    latent_loss = (0.5 * h.pow(2).sum(1)).mean()

                    reg_rec_loss = rec_loss + args.decoder_l_lambda * latent_loss
                    encoder_optimizer.zero_grad()
                    decoder_optimizer.zero_grad()
                    reg_rec_loss.backward()

                    encoder_optimizer.step()
                    decoder_optimizer.step()

                ######### DECODER UPDATE ###################

                if global_step % 100 == 0:
                    ############## ADD AUTOENCODER DATA #################
                    writer.add_scalar("losses/rec_loss",
                                      rec_loss.item(), global_step)
                    writer.add_scalar("losses/reg_rec_loss",
                                      reg_rec_loss.item(), global_step)
                    ############## ADD AUTOENCODER DATA #################

                ########## SAVE MODEL ################
                if (args.save_model & global_step % 100000 == 0) or (args.save_model and (global_step + 1) == args.total_timesteps):
                    model_path = f"runs/{run_name}/{args.exp_name}.pt"
                    torch.save((actor.state_dict(), critic.state_dict(),
                                decoder.state_dict()), model_path)
                ######### SAVE MODEL #################

    if args.save_model and (global_step + 1) == args.total_timesteps:
        print(f"model saved to {model_path}")

    env.close()
    writer.close()
