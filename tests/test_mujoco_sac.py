import subprocess


def test_mujoco():
    """
    Test mujoco
    """
    subprocess.run(
        "python cleanrl/sac_continuous_action.py --env-id Hopper-v4 --batch-size 128 --total-timesteps 135",
        shell=True,
        check=True,
    )
    subprocess.run(
        "python cleanrl/sac_ae_continuous_action.py --env-id Hopper-v4 --batch-size 128 --total-timesteps 135 --no-adjust-camera",
        shell=True,
        check=True,
    )
