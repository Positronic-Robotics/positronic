import numpy as np
import pytest

from positronic.teleop.leader import LeaderFollow

FOLLOWER = np.array([0.0, 0.5, -0.5, 0.0, 0.2, 0.0])


def test_a_follower_follows_only_after_the_clutch_and_once_its_leader_is_near():
    follow = LeaderFollow(meet_rad=0.1)
    follow.meet(FOLLOWER, FOLLOWER)
    assert not follow.on and not follow.waiting

    follow.wait()
    far = np.array([0.0, 0.5, -0.5, 0.0, 0.2, 0.3])
    follow.meet(far, FOLLOWER)
    assert follow.waiting and not follow.on

    near = np.array([0.05, 0.45, -0.45, 0.0, 0.25, 0.08])
    follow.meet(near, FOLLOWER)
    assert follow.on and not follow.waiting

    follow.turn_off()
    assert not follow.on and not follow.waiting


def test_a_leader_with_a_value_that_is_not_finite_never_meets_its_follower():
    follow = LeaderFollow(meet_rad=0.1)
    follow.wait()
    follow.meet(np.array([np.nan, *FOLLOWER[1:]]), FOLLOWER)
    assert follow.waiting and not follow.on


def test_a_leader_with_another_joint_count_is_refused():
    follow = LeaderFollow(meet_rad=0.1)
    follow.wait()
    with pytest.raises(ValueError, match='a leader with 5 joints cannot lead a follower with 6'):
        follow.meet(FOLLOWER[:5], FOLLOWER)


@pytest.mark.parametrize('meet_rad', [0.0, -0.1, float('nan'), float('inf')])
def test_a_meet_distance_that_is_not_finite_and_positive_is_refused(meet_rad: float):
    with pytest.raises(ValueError, match='meet_rad must be finite and positive'):
        LeaderFollow(meet_rad)
