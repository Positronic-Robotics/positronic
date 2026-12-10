"""``positronic`` declares the extensions that ``positronic_policy`` finds by entry point (its ``extensions``)."""

from positronic_policy.extensions import MODEL_FRAME_CHECK, TRAINING_ENCODER, extension

from positronic.dataset.transforms.episode import Derive
from positronic.drivers.roboarm.ik import check_frame_sites


def test_positronic_declares_the_training_encoder_and_the_model_frame_check():
    assert extension(TRAINING_ENCODER) is Derive
    assert extension(MODEL_FRAME_CHECK) is check_frame_sites
