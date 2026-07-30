import torch as th
import numpy as np
from typing import Any
from motornet import environment as env
import random


class MultitaskEnv(env.Environment):
    """Base class for MotorNet reaching tasks with shared timing and inputs.

    The environment models trials with four epochs: a stable period, a delay
    period, a movement period, and a final hold period. Subclasses define the
    task-specific trajectory in :meth:`_configure_task`; this base class handles
    reset parsing, observation construction, stepping, common trajectory helpers,
    and supervised kinematic trial generation.

    Args:
        network: :class:`motornet.nets.layers.Network` object class or subclass. This is the network that will perform
        the task.
        name: `String`, the name of the task object instance.
        deriv_weight: `Float`, the weight of the muscle activation's derivative contribution to the default muscle L2
        loss.
        zero_feedback: `Boolean`, whether to omit visual and proprioceptive feedback from observations.
        single_env: `Boolean`, whether to omit the multi-task rule input from observations.
        **kwargs: This is passed as-is to the parent :class:`Task` class.
    """

    def __init__(self, *args, **kwargs):
        """Initialize shared reaching-task configuration before MotorNet setup."""
        # MotorNet builds spaces by calling reset() during its constructor, so
        # subclass-independent flags must exist before super().__init__ runs.
        self.zero_feedback = kwargs.pop("zero_feedback", False)
        # Validate the flag strictly because observation size depends on it.
        if type(self.zero_feedback) is not bool:
            raise TypeError("zero_feedback must be a boolean")
        # Remove the task-layout flag from kwargs before passing the rest to MotorNet.
        self.single_env = kwargs.pop("single_env", False)
        # Validate the flag strictly because it changes the observation layout.
        if type(self.single_env) is not bool:
            raise TypeError("single_env must be a boolean")
        # Fixed number of simulation steps before the delay epoch begins.
        self.stable_time = 25
        # Fixed number of simulation steps spent holding the final trajectory point.
        self.hold_time = 25
        # Let MotorNet initialize the effector, spaces, buffers, and parent state.
        super().__init__(*args, **kwargs)
        # Allocate per-observation-feature noise scales after the observation size is known.
        self.obs_noise = [0.0] * self._get_obs_size()
        # The target exposed in info; it changes over epochs as the trial progresses.
        self.hidden_goal = None
        # Fixed integration timestep retained for code that reads task timing.
        self.dt = 0.01
        # Go cue is configured on reset once timing is known.
        self.go_cue = None
        # Retained for compatibility with older task code that may inspect it.
        self.initial_pos = None
        # Placeholder trajectory so attributes exist before the first reset.
        self.traj = th.empty(size=(1, 1, 1))

    def get_obs(
        self, action=None, deterministic: bool = False, t: int | None = None
    ) -> th.Tensor | np.ndarray:
        """Return the current observation vector for the reaching task.

        Observations are concatenated in this order: optional one-hot rule
        input, speed scalar, go cue, visual task input, optional MotorNet visual
        feedback, optional proprioceptive feedback, and the configured stack of
        previous actions. Gaussian noise is applied unless ``deterministic`` is
        true.

        Args:
            t: Trial timestep used to index time-varying inputs.
            action: Latest actuator command used to update the action history.
            deterministic: If true, return observations without observation noise.

        Returns:
            Observation tensor or detached numpy-compatible array, depending on
            the parent environment's ``differentiable`` setting.
        """
        # Push the newest action and sensor readings into MotorNet's observation buffers.
        self.update_obs_buffer(action=action)

        # Reset must configure go_cue before observations can be indexed by time.
        assert self.go_cue is not None

        # Accumulate observation components before concatenating along feature dim.
        obs_as_list = []
        # Multi-task environments include a 10-dimensional rule one-hot vector.
        if not self.single_env:
            obs_as_list.append(self.rule_input)
        # Add task inputs that are explicitly scheduled over trial time.
        obs_as_list.extend(
            [
                self.speed_scalar[:, t],
                self.go_cue[:, t],
                self.vis_inp[:, t],
            ]
        )
        # Feedback can be hidden for experiments that train from task inputs only.
        if not self.zero_feedback:
            obs_as_list.append(self.obs_buffer["vision"][0])
            obs_as_list.append(self.obs_buffer["proprioception"][0])
        # Append the requested number of previous action vectors.
        obs_as_list += self.obs_buffer["action"][: self.action_frame_stacking]

        # Form the final flat feature vector for each batch element.
        obs = th.cat(obs_as_list, dim=-1)

        # Apply observation noise only for stochastic rollouts.
        if deterministic is False:
            # Use the configured noise vector when it matches the current layout.
            noise = self.obs_noise
            # Fall back to zero noise if flags changed the feature count after init.
            if len(noise) != obs.shape[-1]:
                noise = [0.0] * obs.shape[-1]
            # Delegate noise sampling/application to MotorNet's helper.
            obs = self.apply_noise(obs, noise=noise)

        # Keep gradients for differentiable training, otherwise return detached data.
        return obs if self.differentiable else self.detach(obs)

    def _get_obs_size(self):
        """Return the observation feature count implied by the current flags."""
        # Base task inputs are speed, cue, visual input, plus optional rule one-hot.
        base_size = 4 if self.single_env else 14
        # Start with no sensor feedback and add it only when feedback is visible.
        feedback_size = 0
        # Visual feedback contributes xy endpoint state; proprioception contributes muscle state.
        if not self.zero_feedback:
            feedback_size += self.skeleton.space_dim
            feedback_size += 2 * self.effector.n_muscles
        # Previous actions add one muscle command vector per stacked frame.
        action_size = self.effector.n_muscles * self.action_frame_stacking
        # Total observation length is the sum of task inputs, feedback, and action history.
        return base_size + feedback_size + action_size

    def step(
        self,
        action: th.Tensor | np.ndarray,
        deterministic: bool = False,
        t: int | None = None,
        **kwargs,
    ) -> tuple[th.Tensor | np.ndarray, None | np.ndarray, bool, bool, dict[str, Any]]:
        """Perform one MotorNet simulation step and update the time-varying goal.

        Args:
            t: Current trial timestep. This indexes scheduled inputs and determines termination.
            action: `Tensor` or `numpy.ndarray`, the input drive to the actuators.
            **kwargs: Passed as-is to :meth:`motornet.effector.Effector.step()`.
                This is mainly useful for `endpoint_load` or `joint_load` kwargs.

        Returns:
            Tuple of observation, reward, terminated flag, and step info. Reward
            is zero for non-differentiable use and ``None`` for differentiable
            use.
        """

        # Convert numpy/list actions to torch tensors on the environment device.
        action = (
            action
            if th.is_tensor(action)
            else th.tensor(action, dtype=th.float32).to(self.device)
        )
        # This environment does not add action noise, so noisy_action is an alias.
        noisy_action = action

        # Advance the MotorNet effector by one step using the actuator command.
        self.effector.step(noisy_action, **kwargs)

        # Build the observation after the effector state has advanced.
        obs = self.get_obs(action=noisy_action, t=t)
        # MotorNet expects no reward during differentiable training and zeros otherwise.
        reward = (
            None if self.differentiable else np.zeros((self.detach(action.shape[0]), 1))
        )
        # Mark the episode terminated when the current timestep reaches the final step.
        terminated = bool(t >= self.max_ep_duration)
        # Convert absolute trial time into a movement-trajectory index.
        t_delay_shifted = t - self.epoch_bounds["movement"][0]

        # Before movement starts, the target stays at the first trajectory point.
        if t < self.epoch_bounds["delay"][1]:
            self.hidden_goal = self.traj[:, 0, :]
        # During movement, the target follows the trajectory point for this step.
        elif (
            t >= self.epoch_bounds["movement"][0]
            and t < self.epoch_bounds["movement"][1]
        ):
            self.hidden_goal = self.traj[:, t_delay_shifted, :].clone()
        # During hold, the target stays at the final trajectory point.
        elif t >= self.epoch_bounds["hold"][0]:
            self.hidden_goal = self.traj[:, -1, :].clone()

        # Return state/action/goal diagnostics in the same style as MotorNet.
        info = {
            "states": self._maybe_detach_states(),
            "action": action,
            "noisy action": noisy_action,
            "goal": self.hidden_goal
            if self.differentiable
            else self.detach(self.hidden_goal),
        }

        # Expose the MotorNet-style step tuple used by this package.
        return obs, reward, terminated, False, info

    def choose_delay(self, delay_cond, custom_delay):
        """Choose the delay epoch length from condition options or random sampling."""
        # Canonical delay conditions used across reaching tasks.
        delay_times = [25, 50, 75]
        # Explicit condition index takes precedence over all other delay choices.
        if delay_cond is not None:
            delay_time = delay_times[delay_cond]
        # A custom integer delay is useful for controlled sweeps outside presets.
        elif custom_delay is not None:
            delay_time = custom_delay
        # Default training behavior samples one of the canonical delay lengths.
        else:
            delay_time = random.choice(delay_times)
        # Return a scalar number of simulation steps.
        return delay_time

    def _reset_trial_options(self, seed, options):
        """Parse reset options, reset the effector, and return common values.

        Args:
            seed: Optional random seed passed through MotorNet's generator helper.
            options: Optional reset dictionary containing batch size, condition
                indices, deterministic flag, and timing overrides.

        Returns:
            Normalized options, batch metadata, selected condition controls,
            deterministic flag, and the initial joint state.
        """
        # Configure MotorNet's random generator for reproducible resets.
        self._set_generator(seed=seed)
        # Treat missing options as an empty reset configuration.
        options = {} if options is None else options
        # Batch size defaults to one trial when not specified.
        batch_size: int = options.get("batch_size", 1)
        # Build the default initial arm state for every batch element.
        joint_state = self._initial_joint_state(batch_size)
        # Deterministic resets skip observation noise in the first observation.
        deterministic: bool = options.get("deterministic", False)
        # Reset the MotorNet effector to the chosen batch and joint state.
        self.effector.reset(
            options={"batch_size": batch_size, "joint_state": joint_state}
        )
        # Return every common option needed by reset and task configuration.
        return (
            options,
            batch_size,
            options.get("reach_conds", None),
            options.get("speed_cond", None),
            options.get("delay_cond", None),
            options.get("custom_delay", None),
            deterministic,
            joint_state,
        )

    def _initial_joint_state(self, batch_size):
        """Return the default repeated initial joint state used by all tasks.

        Args:
            batch_size: Number of identical initial joint states to create.

        Returns:
            Tensor with shape ``(batch_size, 4)`` containing two joint positions
            followed by two initial joint velocities.
        """
        # Construct one initial state from MotorNet's joint position bounds.
        return (
            th.tensor(
                [
                    # First joint starts offset from the midpoint of its range.
                    self.effector.pos_range_bound[0] * 0.5
                    + self.effector.pos_upper_bound[0]
                    + 0.1,
                    # Second joint starts offset from the midpoint of its range.
                    self.effector.pos_range_bound[1] * 0.5
                    + self.effector.pos_upper_bound[1]
                    + 0.5,
                    # Initial velocity for the first joint.
                    0,
                    # Initial velocity for the second joint.
                    0,
                ]
            )
            # Add a batch dimension to the single joint-state vector.
            .unsqueeze(0)
            # Repeat the same initial state across the requested batch.
            .repeat(batch_size, 1)
        )

    def _configure_timing(
        self,
        batch_size,
        testing,
        speed_cond,
        delay_cond,
        custom_delay,
        train_movement_times,
        test_movement_times,
        speed_denominator,
        set_half_movement=False,
    ):
        """Configure epoch bounds, speed scalar, and episode duration.

        Args:
            batch_size: Number of parallel trials being reset.
            testing: Whether to draw movement times from the testing grid.
            speed_cond: Optional index into the selected movement-time grid.
            delay_cond: Optional index into the canonical delay-time grid.
            custom_delay: Optional explicit delay length in timesteps.
            train_movement_times: Candidate movement durations for training.
            test_movement_times: Candidate movement durations for testing.
            speed_denominator: Normalizer used to encode movement speed.
            set_half_movement: Whether to store ``half_movement_time`` for
                cyclic or figure-eight tasks.
        """
        # Pick the delay duration before deriving downstream epoch boundaries.
        self.delay_time = self.choose_delay(delay_cond, custom_delay)

        # Select the appropriate movement-duration grid for train or test mode.
        movement_times = test_movement_times if testing else train_movement_times
        # Sample movement duration unless an explicit speed condition is supplied.
        if speed_cond is None:
            self.movement_time = random.choice(movement_times)
        else:
            self.movement_time = movement_times[speed_cond]

        # Some trajectories need the halfway index for visual targets or shape construction.
        if set_half_movement:
            self.half_movement_time = int(self.movement_time / 2)

        # Store half-open epoch bounds in absolute timestep coordinates.
        self.epoch_bounds = {
            "stable": (0, self.stable_time),
            "delay": (self.stable_time, self.stable_time + self.delay_time),
            "movement": (
                self.stable_time + self.delay_time,
                self.stable_time + self.delay_time + self.movement_time,
            ),
            "hold": (
                self.stable_time + self.delay_time + self.movement_time,
                self.stable_time
                + self.delay_time
                + self.movement_time
                + self.hold_time,
            ),
        }

        # Encode faster movements with larger scalar values.
        speed_scale = 1 - (self.movement_time / speed_denominator)
        # Build a time series that is zero during stable and constant thereafter.
        self.speed_scalar = th.cat(
            [
                th.zeros(size=(batch_size, self.epoch_bounds["stable"][1], 1)),
                speed_scale
                * th.ones(
                    size=(
                        batch_size,
                        self.epoch_bounds["hold"][1] - self.epoch_bounds["stable"][1],
                        1,
                    )
                ),
            ],
            dim=1,
        )
        # Last valid timestep is one less than the total trial length.
        self.max_ep_duration = self.epoch_bounds["hold"][1] - 1

    def _set_static_inputs(self, batch_size, rule_index):
        """Set the go cue and one-hot rule input for a reset.

        Args:
            batch_size: Number of parallel trials being reset.
            rule_index: Index of the task identity in the 10-dimensional rule vector.
        """
        # Go cue is off through stable and delay, then on through movement and hold.
        self.go_cue = th.cat(
            [
                th.zeros(size=(batch_size, self.epoch_bounds["delay"][1], 1)),
                th.ones(
                    size=(
                        batch_size,
                        self.epoch_bounds["hold"][1] - self.epoch_bounds["movement"][0],
                        1,
                    )
                ),
            ],
            dim=1,
        )
        # Allocate a one-hot rule vector for each batch element.
        self.rule_input = th.zeros(size=(batch_size, 10))
        # Mark the active task identity used by multi-task training.
        self.rule_input[:, rule_index] = 1

    def _fingertip_from_joint_state(self, joint_state):
        """Convert a joint state to the fingertip position used as trajectory origin."""
        # joint2cartesian returns position and velocity components; keep position only.
        return self.joint2cartesian(joint_state).chunk(2, dim=-1)[0]

    def _direction_angles(self, testing):
        """Return the direction grid used for train or test resets."""
        # Testing uses twice as many directions for denser condition evaluation.
        if testing:
            return th.linspace(0, 2 * np.pi, 33)[:-1]
        # Training uses 16 evenly spaced directions around the circle.
        return th.linspace(0, 2 * np.pi, 17)[:-1]

    def _condition_indices(self, reach_conds, num_conditions, batch_size):
        """Return condition indices from explicit options or random sampling."""
        # Sample one condition per batch element when no explicit condition is given.
        if reach_conds is None:
            return th.randint(0, num_conditions, (batch_size,))
        # Scalar conditions are wrapped as a one-element tensor.
        if isinstance(reach_conds, (int, float)):
            return th.tensor([reach_conds])
        # Tensor or numpy arrays are assumed to already contain condition indices.
        if isinstance(reach_conds, (th.Tensor, np.ndarray)):
            return reach_conds
        # Unsupported condition formats should fail immediately.
        raise TypeError

    def _unit_circle_points(self, angles):
        """Return unit-circle xy points for a tensor of angles."""
        # Convert each angle into its x/y coordinates on the unit circle.
        return th.stack([th.cos(angles), th.sin(angles)], dim=1)

    def _arc_points(self, start_angle, end_angle, movement_time):
        """Return scaled arc trajectory points between two angles."""
        # Sample angles uniformly across the requested movement duration.
        traj_points = th.linspace(start_angle, end_angle, movement_time)
        # Convert sampled angles to xy points.
        points = self._unit_circle_points(traj_points)
        # Shift and scale the unit circle arc into the task's reach workspace.
        return (points + th.tensor([[1, 0]])) * 0.25 * 0.5

    def _sinusoid_points(self, movement_time, sign=1):
        """Return scaled sinusoidal trajectory points."""
        # Move monotonically forward along x for the full movement duration.
        x_points = th.linspace(0, 1, movement_time)
        # Oscillate in y, with sign controlling upward or downward phase.
        y_points = sign * th.sin(th.linspace(0, 2 * np.pi, movement_time))
        # Stack and scale the sinusoid into the task's reach workspace.
        return th.stack([x_points, y_points], dim=1) * 0.25 * th.tensor([1, 0.5])

    def _figure_eight_points(self, half_movement_time, sign=1):
        """Return scaled figure-eight trajectory points."""
        # First half moves forward along x.
        x_points_forward = th.linspace(0, 1, half_movement_time)
        # First half traces one signed sinusoidal lobe.
        y_points_forward = sign * th.sin(th.linspace(0, 2 * np.pi, half_movement_time))

        # Second half moves back to the starting x coordinate.
        x_points_back = th.linspace(1, 0, half_movement_time)
        # Second half mirrors the lobe to complete the figure-eight path.
        y_points_back = -sign * th.sin(th.linspace(2 * np.pi, 0, half_movement_time))

        # Scale the forward lobe into the task workspace.
        points_forward = (
            th.stack([x_points_forward, y_points_forward], dim=1)
            * 0.25
            * th.tensor([1, 0.5])
        )
        # Scale the return lobe with the same workspace dimensions.
        points_back = (
            th.stack([x_points_back, y_points_back], dim=1) * 0.25 * th.tensor([1, 0.5])
        )
        # Concatenate forward and return lobes into one full trajectory.
        return th.cat([points_forward, points_back], dim=0)

    def _rotated_trajectory(self, points, fingertip, batch_size, reach_conds, testing):
        """Rotate points according to condition choices and center them on fingertip."""
        # Build the train or test grid of possible rotation angles.
        rot_angle = self._direction_angles(testing)
        # Allocate the batch of rotated xy trajectories.
        rotated_points = th.zeros(size=(batch_size, points.shape[0], 2))
        # Resolve condition indices for the current batch.
        point_idx = self._condition_indices(reach_conds, rot_angle.size(0), batch_size)

        # Rotate one trajectory per batch element using its selected angle.
        for i, theta in enumerate(rot_angle[point_idx]):
            # Compute the rotation matrix entries for this condition.
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            # Build a 2D rotation matrix.
            rotation = th.tensor([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
            # Apply the rotation to every point in the template path.
            rotated_points[i] = (rotation @ points.T).T

        # Center each rotated path on the corresponding fingertip position.
        return rotated_points + fingertip[:, None, :]

    def _line_trajectory(self, start, end, steps, batch_size):
        """Return a batched straight-line trajectory from start to end."""
        # Build interpolation weights from start point to end point.
        weights = th.linspace(0, 1, steps).repeat(batch_size, 1)
        # Interpolate x coordinates independently for every batch element.
        x_points = start[:, None, 0] + weights * (end[:, None, 0] - start[:, None, 0])
        # Interpolate y coordinates independently for every batch element.
        y_points = start[:, None, 1] + weights * (end[:, None, 1] - start[:, None, 1])
        # Combine x and y into a batched ``(batch, steps, 2)`` trajectory.
        return th.stack([x_points, y_points], dim=-1)

    def _set_visual_input(self, batch_size, target):
        """Set visual input from a stable zero period and repeated target."""
        # Accept either ``(batch, xy)`` or ``(batch, time, xy)`` target tensors.
        if target.dim() == 2:
            target = target.unsqueeze(1)
        # Visual target is hidden during stable and shown after delay starts.
        self.vis_inp = th.cat(
            [
                th.zeros(
                    size=(
                        batch_size,
                        self.epoch_bounds["stable"][1],
                        self.traj.shape[-1],
                    )
                ),
                target.repeat(
                    1, self.epoch_bounds["hold"][1] - self.epoch_bounds["delay"][0], 1
                ),
            ],
            dim=1,
        )

    def _kinematic_targets(self):
        """Return the full target trajectory without stepping a MotorNet effector."""
        # Stable and delay periods repeat the first trajectory point.
        return th.cat(
            [
                self.traj[:, :1, :].repeat(1, self.epoch_bounds["delay"][1], 1),
                # Movement period follows the configured trajectory.
                self.traj,
                # Hold period repeats the final trajectory point.
                self.traj[:, -1:, :].repeat(1, self.hold_time, 1),
            ],
            dim=1,
        )

    def _supervised_observations(self, inp_size):
        """Build observations with arm feedback and previous-action inputs set to zero."""
        # Accumulate kinematic-training inputs before padding to model input size.
        obs_parts = []
        # Include the task rule vector unless generating a single-task input layout.
        if not getattr(self, "single_env", False):
            obs_parts.append(
                self.rule_input[:, None, :].repeat(1, self.speed_scalar.shape[1], 1)
            )
        # Kinematic training uses only task inputs: speed, go cue, and visual target.
        obs_parts.extend([self.speed_scalar, self.go_cue, self.vis_inp])
        # Concatenate all time-varying task inputs into one observation tensor.
        obs = th.cat(obs_parts, dim=-1)
        # Refuse impossible padding requests instead of silently truncating features.
        if obs.shape[-1] > inp_size:
            raise ValueError(
                f"inp_size must be at least {obs.shape[-1]} for kinematic training"
            )

        # Pad missing feedback/action features with zeros to match the network input.
        padding = th.zeros((*obs.shape[:-1], inp_size - obs.shape[-1]))
        # Return the padded supervised input sequence.
        return th.cat([obs, padding], dim=-1)

    @classmethod
    def generate_supervised_trial(
        cls,
        batch_size,
        testing=False,
        reach_conds=None,
        speed_cond=None,
        delay_cond=None,
        custom_delay=None,
        inp_size=28,
        single_env=False,
    ):
        """Generate task inputs and xy targets without constructing a MotorNet arm.

        This helper constructs a lightweight uninitialized task object and calls
        the subclass trajectory configuration directly. It is intended for
        supervised kinematic training where only task inputs and xy targets are
        needed.
        """
        # Allocate an instance without invoking MotorNet's full Environment constructor.
        task = cls.__new__(cls)
        # Mirror the default timing constants used by normal environment instances.
        task.stable_time = 25
        task.hold_time = 25
        # Store the desired observation layout for supervised inputs.
        task.single_env = single_env
        # Supervised targets start from the origin because no arm is constructed.
        fingertip = th.zeros(size=(batch_size, 2))
        # Let the concrete task configure timing, inputs, trajectory, and hidden goal.
        task._configure_task(
            batch_size,
            testing,
            reach_conds,
            speed_cond,
            delay_cond,
            custom_delay,
            fingertip,
        )
        # Return inputs, targets, and epoch metadata for training/evaluation code.
        return (
            task._supervised_observations(inp_size),
            task._kinematic_targets(),
            task.epoch_bounds,
        )

    def _finalize_reset(self, batch_size, deterministic):
        """Initialize observation buffers and return the reset observation/info."""
        # Start each trial with a zero actuator command.
        action = th.zeros((batch_size, self.action_space.shape[0])).to(self.device)

        # Fill proprioceptive history with the initial proprioceptive state.
        self.obs_buffer["proprioception"] = [self.get_proprioception()] * len(
            self.obs_buffer["proprioception"]
        )
        # Fill visual feedback history with the initial visual state.
        self.obs_buffer["vision"] = [self.get_vision()] * len(self.obs_buffer["vision"])
        # Fill action history with zero actions.
        self.obs_buffer["action"] = [action] * self.action_frame_stacking

        # Detach the action for non-differentiable environments to match MotorNet style.
        action = action if self.differentiable else self.detach(action)
        # Build the initial observation at timestep zero.
        obs = self.get_obs(0, deterministic=deterministic)
        # Package initial diagnostic state in the same schema as step().
        info = {
            "states": self._maybe_detach_states(),
            "action": action,
            "noisy action": action,
            "goal": self.hidden_goal
            if self.differentiable
            else self.detach(self.hidden_goal),
        }
        # Return the Gymnasium-style reset tuple.
        return obs, info

    def reset(
        self,
        *,
        testing: bool = False,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and configure a new reaching trial.

        Args:
            testing: If true, use denser condition grids and testing movement times.
            seed: Optional random seed for reproducible condition sampling.
            options: Optional reset controls. Supported keys include
                ``batch_size``, ``reach_conds``, ``speed_cond``, ``delay_cond``,
                ``custom_delay``, and ``deterministic``.

        Returns:
            Initial observation and info dictionary for the configured trial.
        """
        # Parse common reset options and reset the MotorNet effector state.
        (
            _,
            batch_size,
            reach_conds,
            speed_cond,
            delay_cond,
            custom_delay,
            deterministic,
            joint_state,
        ) = self._reset_trial_options(seed, options)
        # Convert the initial joint state into the xy position where trajectories start.
        fingertip = self._fingertip_from_joint_state(joint_state)
        # Let the concrete subclass configure task-specific timing and trajectory.
        self._configure_task(
            batch_size,
            testing,
            reach_conds,
            speed_cond,
            delay_cond,
            custom_delay,
            fingertip,
        )
        # Initialize observation buffers and return the first observation.
        return self._finalize_reset(batch_size, deterministic)

    def _configure_task(
        self,
        batch_size,
        testing,
        reach_conds,
        speed_cond,
        delay_cond,
        custom_delay,
        fingertip,
    ):
        """Configure task-specific timing, inputs, trajectory, and hidden goal.

        Subclasses must set at least ``self.traj``, ``self.vis_inp``,
        ``self.hidden_goal``, and any timing/input attributes needed by
        :meth:`get_obs`.
        """
        # MotornetEnv only defines the shared reset pipeline; subclasses define paths.
        raise NotImplementedError
