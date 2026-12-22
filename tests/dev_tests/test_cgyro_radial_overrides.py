'''
Per-radius CGYRO options: `extraOptions_radial` turns radius selectors into the one-value-per-radius
lists of extraOptions, and SIMtools.modifyInputs picks the list element of each radius.
'''

import pytest

from mitim_modules.powertorch.physics_models.utils.per_iter_overrides import RadialOverrides, PerIterOverrides

ROA = [0.35, 0.55, 0.75, 0.875, 0.943]
RHO = [0.30, 0.48, 0.67, 0.80, 0.89]


def merge(spec, baseline):
    return RadialOverrides(spec).merge(baseline, rho=RHO, roa=ROA)


def test_no_spec_returns_the_baseline_as_a_new_dict():
    baseline = {"MAX_TIME": 500}
    out = merge(None, baseline)
    assert out == baseline and out is not baseline


def test_roa_selector_builds_the_per_radius_list():
    out = merge({"roa>=0.85": {"MAX_TIME": 300, "N_RADIAL": 480}}, {"MAX_TIME": 500, "N_RADIAL": 240, "DELTA_T": 0.01})
    assert out["MAX_TIME"] == [500, 500, 500, 300, 300]
    assert out["N_RADIAL"] == [240, 240, 240, 480, 480]
    assert out["DELTA_T"] == 0.01


def test_rho_selector_and_spaces_in_the_key():
    assert merge({" rho < 0.4 ": {"MAX_TIME": 800}}, {"MAX_TIME": 500})["MAX_TIME"] == [800, 500, 500, 500, 500]


def test_later_key_wins_and_a_list_baseline_is_kept():
    out = merge({"roa>0.5": {"MAX_TIME": 400}, "roa>0.9": {"MAX_TIME": 200}}, {"MAX_TIME": [900, 500, 500, 500, 500]})
    assert out["MAX_TIME"] == [900, 400, 400, 400, 200]


def test_baseline_is_not_mutated():
    baseline = {"MAX_TIME": [500] * 5}
    merge({"roa>=0.85": {"MAX_TIME": 300}}, baseline)
    assert baseline["MAX_TIME"] == [500] * 5


def test_key_selecting_no_radius_changes_nothing():
    assert merge({"roa>=0.99": {"MAX_TIME": 300}}, {"MAX_TIME": 500}) == {"MAX_TIME": 500}


def test_override_without_a_baseline_value_raises():
    with pytest.raises(ValueError, match="no value in extraOptions"):
        merge({"roa>=0.85": {"MAX_TIME": 300}}, {})


@pytest.mark.parametrize("key", ["0.85", "r>=0.85", "roa=0.85", "roa>=edge"])
def test_malformed_key_raises(key):
    with pytest.raises(ValueError):
        merge({key: {"MAX_TIME": 300}}, {"MAX_TIME": 500})


def test_after_the_per_iteration_overrides():
    per_iter = PerIterOverrides({"0": {"MAX_TIME": 800}}).merge({"MAX_TIME": 100}, 0)
    assert merge({"roa>=0.85": {"MAX_TIME": 300}}, per_iter)["MAX_TIME"] == [800, 800, 800, 300, 300]


def test_modify_inputs_picks_the_value_of_each_radius():
    from mitim_tools.simulation_tools import SIMtools

    class Input:
        def __init__(self):
            self.controls, self.plasma, self.species, self.num_recorded = {"MAX_TIME": 100}, {}, {}, 1

    options = merge({"roa>=0.85": {"MAX_TIME": 300}}, {"MAX_TIME": 500})
    values = [SIMtools.modifyInputs(Input(), extraOptions=options, position_change=i, controls_file='input.cgyro.controls').controls["MAX_TIME"] for i in range(len(ROA))]
    assert values == [500, 500, 500, 300, 300]
