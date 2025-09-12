# **PyTorch SAC+AE for CleanRL**

This project is an adaptation of the **Soft Actor-Critic with Autoencoders (SAC+AE)** methodology for use with [CleanRL](https://github.com/vwxyzjn/cleanrl), a popular framework known for its single-file implementations and ease of benchmarking in reinforcement learning (RL). The methodology is originally from the paper, ***Improving Sample Efficiency in Model-Free Reinforcement Learning from Images***. The original code is available [here](https://github.com/denisyarats/pytorch_sac_ae/tree/master).

***

## **Purpose**

The primary purpose of this adaptation is to allow the **SAC+AE** model to be benchmarked on **Mujoco environments**. The **DeepMind Control Suite (DMC)** is usually used for benchmarking models that learn from images, so I always wondered how these models would perform in different environments.

***

## **Features**

* **CleanRL Integration:** This project integrates the **SAC+AE** algorithm into the **CleanRL** framework, allowing for easy experimentation and benchmarking.
* **Mujoco Compatibility:** The adaptation enables the **SAC+AE** model to learn directly from pixel observations in standard **Mujoco** environments.

- **Calculation of the encoder output dimensions** is added.
- **Image Preprocessing** Grayscale Conversion, Image Subsetting and Downsampling are integrated for performance testing.
- **Vectorized environments are not supported.**

## **About Frame Skip (Action Repeat)**
The latest versions of Gymnasium's MuJoCo environments (v5) include the option to change the frame_skip (action repeat) parameter. However, because the version of CleanRL used here requires Gymnasium version 0.28.1, which only contains environment versions up to v4, the frame_skip parameter is fixed for each environment. To change it, you must modify a few files within the MuJoCo environment files themselves. Mainly the enviroment file itself, such as Gymnasium\gymnasium\envs\mujoco\half_cheetah_v4.py and the mujoco environment file Gymnasium\gymnasium\envs\mujoco\mujoco_env.py.

An forked version of Gymnasium with these changes for some of the MuJoCo environments can be imported with the requirements-custom-gymnasium.txt file. See more [here](https://github.com/germanova/Gymnasium/tree/custom-v0.28.1).

