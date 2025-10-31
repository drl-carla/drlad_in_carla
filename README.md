# CARLA GymDrive

Carla GymDrive is a powerful framework designed to facilitate reinforcement learning experiments in autonomous driving using the Carla simulator. By providing a gymnasium-like environment, it offers an intuitive and efficient platform for training driving agents using reinforcement learning techniques.

This project / experiments leverages Carla GymDrive. for creating the Carla environment with varied weather conditions. You may access the Carla GymDrive repo and the usage instructions in the following URL {https://github.com/angelomorgado/CARLA-GymDrive}


## Running the A2C / PPO example scripts

This repository includes ready-to-run example training scripts that use Stable Baselines3's A2C and PPO algorithms. Each script configures a fixed scenario (town, weather, road) and trains an agent while saving model checkpoints and TensorBoard logs.

Overview / quick checklist
- Make sure you have the CARLA simulator server installed and running (see the link above). The example scripts set `initialize_server=False`, so you must start the CARLA server before running any script.
- Use a virtual environment and install Python dependencies with `pip install -r requirements.txt`.
- Ensure the CARLA Python API (the `carla` wheel) installed matches the CARLA server version you are running.

Recommended setup (example)

1. Create and activate a virtual environment (conda example):

```bash
conda create -n carla python=3.8
conda activate carla
pip install -r requirements.txt
```

2. Install the CARLA Python API wheel matching your OS and CARLA version. Follow instructions on the CARLA releases page: https://github.com/carla-simulator/carla/releases

3. Start the CARLA server. Examples:

- Linux/macOS (from the CARLA server directory):

```bash
./CarlaUE4.sh -quality-level=Low -ResX=800 -ResY=600
```

- Windows (from the CARLA server directory):

```powershell
CarlaUE4.exe -ResX=800 -ResY=600 -quality-level=Low
```

Note: the exact command depends on your CARLA build; consult the CARLA docs for options and platform-specific instructions.

Run an example script

The repository contains multiple example scripts at the project root. Some example filenames are:

- A2C-Town01-ClearNoon-Road-2.py
- A2C-Town03-ClearNoon-Road-0.py
- A2C-Town10HD-ClearNoon-Road-0.py
- PPO-Town01-ClearNoon-Road-2.py
- PPO-Town03-ClearNoon-Road-0.py
- PPO-Town10HD-ClearNoon-Road-0.py

To run a training script simply call Python on the script. Example:

```bash
python A2C-Town01-ClearNoon-Road-2.py
```

or

```bash
python PPO-Town01-ClearNoon-Road-2.py
```

What these scripts do
- Create a small Stable Baselines3 training loop using a single env wrapped with `DummyVecEnv` and `VecTransposeImage`.
- Save model checkpoints under `models/<script-name>` (see the top of each script for the exact `models_dir`).
- Write TensorBoard logs to `logs/custom_metrics` (or a subfolder per script).

Viewing logs

Open TensorBoard pointed at the `logs` folder created by the scripts. For example:

```bash
tensorboard --logdir logs/custom_metrics
```

Notes and troubleshooting
- The example scripts set `initialize_server=False`. That means they expect a CARLA server instance to already be running on the default host/port. If you want the script to start CARLA for you, change the `initialize_server` parameter when the environment is created (not recommended for production runs).
- If you see errors about the `carla` Python package, verify you installed the Python API wheel that matches your CARLA server version and your Python interpreter (OS and Python ABI).
- If the simulator runs out of memory or crashes after many episodes, see the "Known Issues" section above — the repo includes a map-reload workaround and notes about CARLA stability.
- If you have GPU-capable PyTorch and the matching CUDA builds installed, SB3 will use them automatically for model training (verify `torch.cuda.is_available()` in your environment).

Saving & outputs
- Models are saved under `models/` by script-specific subfolders (see the top of each script for the exact path).
- Logs are written to `logs/`; TensorBoard shows training metrics, and the scripts also store checkpointed model files with the total timesteps appended.

