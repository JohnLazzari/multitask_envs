# multitask-envs

MotorNet environments for training embodied multitasking networks with PyTorch.
The package provides ten reaching and trajectory-following tasks with a shared
observation format, trial timing, and reset interface.

## Installation

Install the package and its dependencies from the repository root:

```bash
pip install .
```

For development, use an editable install:

```bash
pip install -e .
```

Python 3.9 or newer is required. MotorNet, NumPy, and PyTorch are installed as
package dependencies.

## Environments

All environments can be imported directly from `multitask_envs`:

| Class | Task |
| --- | --- |
| `Reach` | Straight reach to a target |
| `ClkCurvedReach` | Clockwise curved reach |
| `CClkCurvedReach` | Counterclockwise curved reach |
| `Sinusoid` | Sinusoidal trajectory |
| `InvSinusoid` | Inverted sinusoidal trajectory |
| `ReachBack` | Straight outward-and-return reach |
| `ClkCycle` | Clockwise circular trajectory |
| `CClkCycle` | Counterclockwise circular trajectory |
| `Figure8` | Figure-eight trajectory |
| `InvFigure8` | Inverted figure-eight trajectory |

```python
from multitask_envs import Reach, Sinusoid, Figure8
```

## Usage

Each class is a MotorNet environment and accepts the constructor arguments
supported by `motornet.environment.Environment`, plus these package-specific
options:

- `single_env=True` removes the task-rule vector from observations.
- `zero_feedback=True` removes visual and proprioceptive feedback from
  observations.

After constructing an environment with a MotorNet effector, reset it and step
through the trial using muscle activations:

```python
from multitask_envs import Reach

# Pass the MotorNet effector and any other Environment options required by
# your MotorNet version.
env = Reach(effector=effector)

observation, info = env.reset(
    seed=42,
    options={"batch_size": 32, "deterministic": True},
)

for t in range(env.max_ep_duration + 1):
    action = policy(observation)
    observation, reward, terminated, info = env.step(t, action)
    if terminated:
        break
```

The environment is differentiable when configured that way through MotorNet.
In differentiable mode, observations are PyTorch tensors and `reward` is
`None`; otherwise observations and rewards are NumPy arrays.

### Reset options

`reset(testing=False, seed=None, options=None)` accepts the following entries
in `options`:

| Option | Meaning |
| --- | --- |
| `batch_size` | Number of parallel trials; defaults to `1` |
| `deterministic` | Disable observation noise |
| `reach_conds` | Select trajectory direction conditions |
| `speed_cond` | Select a movement-speed condition |
| `delay_cond` | Select one of the predefined delay conditions |
| `custom_delay` | Set a custom delay duration in simulation steps |

Set `testing=True` to use the more densely sampled test directions and movement
speeds.

## Kinematic supervised trials

A task can generate inputs and target hand trajectories without constructing a
MotorNet arm. This is useful for supervised training or inspecting task
kinematics:

```python
from multitask_envs import Reach

inputs, targets, epoch_bounds = Reach.generate_supervised_trial(
    batch_size=64,
    testing=False,
    inp_size=28,
)
```

The returned values are batched PyTorch tensors and a dictionary containing the
stable, delay, movement, and hold epoch boundaries.
