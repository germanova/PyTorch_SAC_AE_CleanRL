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
        "python cleanrl/sac_ae_continuous_action.py --seed 1 --env-id Hopper-v4 --total-timesteps 102 --learning_starts 100 --learning_starts_autoencoder 100 --buffer_size 100 --no-adjust-camera",
        shell=True,
        check=True,
    )


test_mujoco()
