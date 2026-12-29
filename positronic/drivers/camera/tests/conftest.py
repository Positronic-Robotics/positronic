import cv2
import pytest


@pytest.fixture(autouse=True)
def _opencv_threads():
    """Give OpenCV back the thread count that a camera run sets."""
    threads = cv2.getNumThreads()
    yield
    cv2.setNumThreads(threads)
