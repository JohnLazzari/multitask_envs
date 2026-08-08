import pytest
import torch as th

from ..multitask_envs import (
    CClkCurvedReach,
    CClkCycle,
    ClkCurvedReach,
    ClkCycle,
    Figure8,
    InvFigure8,
    InvSinusoid,
    Reach,
    ReachBack,
    Sinusoid,
)


ENV_CASES = [
    pytest.param(Reach, 0, id="reach"),
    pytest.param(ClkCurvedReach, 1, id="clk_curved_reach"),
    pytest.param(CClkCurvedReach, 2, id="cclk_curved_reach"),
    pytest.param(Sinusoid, 3, id="sinusoid"),
    pytest.param(InvSinusoid, 4, id="inv_sinusoid"),
    pytest.param(ReachBack, 5, id="reach_back"),
    pytest.param(ClkCycle, 6, id="clk_cycle"),
    pytest.param(CClkCycle, 7, id="cclk_cycle"),
    pytest.param(Figure8, 8, id="figure_eight"),
    pytest.param(InvFigure8, 9, id="inv_figure_eight"),
]


@pytest.mark.parametrize(("env_cls", "rule_index"), ENV_CASES)
def test_generate_supervised_trial_for_each_env(env_cls, rule_index):
    batch_size = 3
    custom_delay = 40
    reach_conds = th.tensor([0, 1, 2])

    inputs, targets, epoch_bounds = env_cls.generate_supervised_trial(
        batch_size=batch_size,
        reach_conds=reach_conds,
        speed_cond=0,
        custom_delay=custom_delay,
        inp_size=28,
    )

    assert isinstance(inputs, th.Tensor)
    assert isinstance(targets, th.Tensor)
    assert inputs.shape == (batch_size, epoch_bounds["hold"][1], 28)
    assert targets.shape == (batch_size, epoch_bounds["hold"][1], 2)

    assert epoch_bounds["stable"] == (0, 25)
    assert epoch_bounds["delay"] == (25, 25 + custom_delay)
    assert epoch_bounds["movement"][0] == epoch_bounds["delay"][1]
    assert epoch_bounds["hold"][0] == epoch_bounds["movement"][1]
    assert epoch_bounds["hold"][1] == epoch_bounds["hold"][0] + 25

    expected_rule = th.zeros(10)
    expected_rule[rule_index] = 1
    assert th.all(inputs[:, :, :10] == expected_rule)

    speed_feature = inputs[:, :, 10]
    go_cue = inputs[:, :, 11]
    visual_input = inputs[:, :, 12:14]
    padded_features = inputs[:, :, 14:]

    assert th.all(speed_feature[:, : epoch_bounds["stable"][1]] == 0)
    assert th.all(speed_feature[:, epoch_bounds["stable"][1] :] > 0)
    assert th.all(go_cue[:, : epoch_bounds["delay"][1]] == 0)
    assert th.all(go_cue[:, epoch_bounds["movement"][0] :] == 1)
    assert th.all(visual_input[:, : epoch_bounds["stable"][1], :] == 0)
    assert th.all(padded_features == 0)

    movement_start = epoch_bounds["movement"][0]
    hold_start = epoch_bounds["hold"][0]
    assert th.allclose(targets[:, :movement_start, :], targets[:, :1, :])
    assert th.allclose(
        targets[:, hold_start:, :], targets[:, hold_start : hold_start + 1, :]
    )


@pytest.mark.parametrize(("env_cls", "_rule_index"), ENV_CASES)
def test_generate_supervised_trial_single_env_layout(env_cls, _rule_index):
    inputs, targets, epoch_bounds = env_cls.generate_supervised_trial(
        batch_size=2,
        reach_conds=th.tensor([0, 1]),
        speed_cond=0,
        delay_cond=0,
        inp_size=8,
        single_env=True,
    )

    assert inputs.shape == (2, epoch_bounds["hold"][1], 8)
    assert targets.shape == (2, epoch_bounds["hold"][1], 2)

    speed_feature = inputs[:, :, 0]
    go_cue = inputs[:, :, 1]
    visual_input = inputs[:, :, 2:4]
    padded_features = inputs[:, :, 4:]

    assert th.all(speed_feature[:, : epoch_bounds["stable"][1]] == 0)
    assert th.all(speed_feature[:, epoch_bounds["stable"][1] :] > 0)
    assert th.all(go_cue[:, : epoch_bounds["delay"][1]] == 0)
    assert th.all(go_cue[:, epoch_bounds["movement"][0] :] == 1)
    assert th.all(visual_input[:, : epoch_bounds["stable"][1], :] == 0)
    assert th.all(padded_features == 0)


def test_generate_supervised_trial_rejects_too_small_input_size():
    with pytest.raises(ValueError, match="inp_size must be at least"):
        Reach.generate_supervised_trial(
            batch_size=1,
            reach_conds=th.tensor([0]),
            speed_cond=0,
            delay_cond=0,
            inp_size=13,
        )
