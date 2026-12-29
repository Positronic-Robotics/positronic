from positronic import keys
from positronic.cfg.hardware import pedal, roboarm
from positronic.drivers.pedal import Pedal
from positronic.drivers.roboarm.trossen.leader import TrossenLeader


def test_the_triple_pedal_builds_a_pedal_reader():
    assert isinstance(pedal.triple.instantiate(), Pedal)


def test_the_trossen_leader_pair_drives_the_left_and_the_right_arm():
    leaders = roboarm.trossen_leaders.instantiate()
    assert set(leaders) == {keys.LEFT_ARM, keys.RIGHT_ARM}
    assert all(isinstance(leader, TrossenLeader) for leader in leaders.values())
